#include "qvac_grid/kernels/deep_gemm_sm90.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>

namespace qvac_grid {
std::int64_t deep_gemm_swizzle_mode(std::int64_t block, std::int64_t element_bytes) {
  for (const std::int64_t mode : {128, 64, 32, 16}) {
    if (block * element_bytes % mode == 0) return mode;
  }
  throw std::runtime_error("unreachable DeepGEMM swizzle");
}

namespace {

std::int64_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

std::int64_t align(std::int64_t value, std::int64_t alignment) {
  return ceil_div(value, alignment) * alignment;
}

// The sgl-deep-gemm SM90 heuristic (SM90ArchSpec and get_best_config) for the
// descriptors native callers build: K-major A and B, no accumulation, no swap
// AB, default heuristics runtime (block N a multiple of 16), 128- or 32-element
// scale blocks. The integer and float conversions are the C++ heuristic's, so
// the same configuration is picked.
enum class Sm90Kernel { kNoSF, k1D2D };

struct Sm90GemmDesc {
  Sm90Kernel kernel{};
  bool batched{};  // GemmType::Batched, else GemmType::Normal
  std::int64_t m{}, n{}, k{}, num_groups{};
  std::int64_t ab_bytes{};  // element size of A and B
  std::int64_t cd_bytes{};  // element size of D (BF16)
  std::int64_t num_sms{};
  std::int64_t sf_granularity = 128;
};

// get_storage_config and get_pipeline_config for one layout.
DeepGemmSm90GemmConfig sm90_config(const Sm90GemmDesc& desc, std::int64_t block_m,
                                   std::int64_t block_n, std::int64_t cluster_m,
                                   std::int64_t cluster_n) {
  constexpr std::int64_t kMaxStages = 16;
  const std::int64_t block_k = 128 / desc.ab_bytes;
  DeepGemmSm90GemmConfig config{
      .block_m = block_m,
      .block_n = block_n,
      .block_k = block_k,
      .cluster_m = cluster_m,
      .cluster_n = cluster_n,
      .swizzle_a = deep_gemm_swizzle_mode(block_k, desc.ab_bytes),
      .swizzle_b = deep_gemm_swizzle_mode(block_k, desc.ab_bytes),
      .swizzle_cd = deep_gemm_swizzle_mode(block_n, desc.cd_bytes),
      .tma_threads = 128,
      .math_threads = block_m <= 64 ? 128 : 256,
  };
  const std::int64_t shared_cd = align(block_m * block_n * desc.cd_bytes, 1024);
  const std::int64_t shared_barriers = kMaxStages * 8 * 2;
  const std::int64_t shared_a = block_m * block_k * desc.ab_bytes;
  const std::int64_t shared_b = block_n * block_k * desc.ab_bytes;
  const bool block32 = desc.sf_granularity == 32;
  const std::int64_t scale_k = block32 ? 32 : block_k;
  const std::int64_t shared_sfa =
      desc.kernel == Sm90Kernel::kNoSF ? 0 : align(block_m * (block_k / scale_k) * 4, 128);
  const std::int64_t uniform_sfb = block32 ? block_n / 32 : (block_k % block_n == 0 ? 1 : 2);
  const std::int64_t shared_extra_sfb =
      desc.kernel == Sm90Kernel::k1D2D ? align(ceil_div(desc.k, scale_k) * 4 * uniform_sfb, 8)
                                       : 0;
  const std::int64_t extra = shared_cd + shared_barriers + shared_extra_sfb;
  const std::int64_t per_stage = shared_a + shared_b + shared_sfa;
  config.stages = std::min((kSm90SharedCapacity - extra) / per_stage, kMaxStages);
  config.shared_bytes = extra + config.stages * per_stage;
  return config;
}

// get_layout_info's modelled cycles: L1/L2 traffic over wave efficiency.
std::int64_t sm90_cycles(const Sm90GemmDesc& desc, const DeepGemmSm90GemmConfig& config) {
  const std::int64_t blocks = ceil_div(desc.m, config.block_m) *
                              ceil_div(desc.n, config.block_n) * desc.num_groups;
  const std::int64_t waves = ceil_div(blocks, desc.num_sms);
  const int l2_bandwidth = static_cast<int>(
      std::min(64. * static_cast<double>(desc.num_sms), 8e6 / (1.3e3)));
  const int l1_bandwidth = static_cast<int>(128 * desc.num_sms);
  const std::int64_t bytes_l2_ab =
      desc.k * (config.block_m / config.cluster_n + config.block_n / config.cluster_m) *
      desc.ab_bytes;
  const std::int64_t bytes_l1_ab = desc.k * (config.block_m + config.block_n) * desc.ab_bytes;
  const std::int64_t bytes_l1_tc =
      desc.k * (std::max<std::int64_t>(64, config.block_m) + config.block_n) * desc.ab_bytes +
      config.block_m * config.block_n * desc.cd_bytes;
  const std::int64_t bytes_cd = config.block_m * config.block_n * desc.cd_bytes;
  const std::int64_t l2_cycles = (bytes_l2_ab + bytes_cd) * blocks / l2_bandwidth;
  const std::int64_t l1_cycles = (bytes_l1_ab + bytes_l1_tc + bytes_cd) * blocks / l1_bandwidth;
  const float wave_efficiency =
      static_cast<float>(blocks) / static_cast<float>(waves * desc.num_sms);
  if (config.cluster_m * config.cluster_n > 1 && waves <= 1)
    return std::numeric_limits<std::int64_t>::max();
  return static_cast<std::int64_t>(
      static_cast<float>(std::max(l1_cycles, l2_cycles)) / wave_efficiency);
}

// get_best_config<SM90ArchSpec>: the first candidate of
// get_layout_candidates' enumeration with the fewest modelled cycles.
template <class Visit>
void sm90_candidates(const Sm90GemmDesc& desc, Visit visit) {
  if (desc.m <= 0 || desc.n <= 0 || desc.k <= 0 || desc.num_groups <= 0 ||
      desc.num_sms <= 0 || desc.num_sms % 2 != 0) {
    throw std::invalid_argument("invalid DeepGEMM GEMM descriptor");
  }
  const bool block32 = desc.sf_granularity == 32;
  const std::int64_t block_k = 128 / desc.ab_bytes;
  const std::int64_t short_k = 8 * block_k;
  const bool allow_small_m = !block32 || desc.k <= 2 * short_k;
  std::vector<std::int64_t> block_m_candidates = {64, 128};
  if (desc.m <= 16 && allow_small_m) block_m_candidates.push_back(16);
  if (desc.m <= 32 && allow_small_m) block_m_candidates.push_back(32);
  block_m_candidates.push_back(256);  // BF16 output
  const std::int64_t block_n_end = desc.kernel == Sm90Kernel::k1D2D ? (block32 ? 128 : 192) : 256;
  const std::int64_t max_cluster = (desc.batched || block32) ? 1 : 2;  // no multicast for Batched

  for (std::int64_t cluster_m = 1; cluster_m <= max_cluster; ++cluster_m) {
    for (std::int64_t cluster_n = 1; cluster_n <= max_cluster; ++cluster_n) {
      if (cluster_m * cluster_n > 2 || desc.num_sms % (cluster_m * cluster_n) != 0) continue;
      for (const std::int64_t block_m : block_m_candidates) {
        for (std::int64_t block_n = block32 ? 32 : 16; block_n <= block_n_end;
             block_n += block32 ? 32 : 16) {
          if (block32 && block_m > (desc.k <= short_k ? 2 * block_k : block_k)) continue;
          // 1D2D kernel unroll requirement.
          if (desc.kernel == Sm90Kernel::k1D2D && block_n > block_k &&
              block_n % (block_n - block_k) != 0 && block_k % (block_n - block_k) != 0)
            continue;
          if (block_m > 128 && block_n > 128) continue;
          const DeepGemmSm90GemmConfig config =
              sm90_config(desc, block_m, block_n, cluster_m, cluster_n);
          if (config.swizzle_a % 64 != 0 || config.swizzle_b % 64 != 0) continue;
          if (config.stages < 3 || (block_m * block_n < 128 * 192 && config.stages < 4))
            continue;
          visit(config);
        }
      }
    }
  }
}

DeepGemmSm90GemmConfig sm90_best_config(const Sm90GemmDesc& desc) {
  std::optional<DeepGemmSm90GemmConfig> best;
  std::int64_t best_cycles = 0;
  sm90_candidates(desc, [&](const DeepGemmSm90GemmConfig& config) {
    const std::int64_t cycles = sm90_cycles(desc, config);
    if (best && cycles >= best_cycles) return;
    best_cycles = cycles;
    best = config;
  });
  if (!best) throw std::runtime_error("no DeepGEMM SM90 layout candidate");
  return *best;
}

}  // namespace

DeepGemmSm90GemmConfig deep_gemm_sm90_bf16_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms) {
  return sm90_best_config(Sm90GemmDesc{.kernel = Sm90Kernel::kNoSF,
                                       .batched = false,
                                       .m = m, .n = n, .k = k, .num_groups = 1,
                                       .ab_bytes = 2, .cd_bytes = 2,
                                       .num_sms = num_sms});
}

DeepGemmSm90GemmConfig deep_gemm_sm90_fp8_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_groups,
    bool batched, std::int64_t num_sms, std::int64_t sf_granularity) {
  if ((sf_granularity != 128 && sf_granularity != 32) ||
      (sf_granularity == 32 && (batched || num_groups != 1)))
    throw std::invalid_argument("unsupported DeepGEMM FP8 scale recipe");
  return sm90_best_config(Sm90GemmDesc{.kernel = Sm90Kernel::k1D2D,
                                       .batched = batched,
                                       .m = m, .n = n, .k = k, .num_groups = num_groups,
                                       .ab_bytes = 1, .cd_bytes = 2,
                                       .num_sms = num_sms,
                                       .sf_granularity = sf_granularity});
}

// SM90FP8Gemm1D2DRuntime::compile_and_launch's template arguments.
// Block32 compiles N/K. With 128-element scales fp8_gemm_nt compiles no dimension in
// (sgl-deep-gemm's compiled_dims='') except N for a wide single-CTA
// 128-row tile, which keeps it free of register spills; fp8_einsum's
// batched GEMM compiles N and K ("nk").
std::vector<std::string> deep_gemm_sm90_fp8_template_arguments(
    const DeepGemmSm90GemmConfig& config, std::int64_t num_groups, bool batched,
    std::int64_t n, std::int64_t k, std::int64_t num_sms,
    std::int64_t sf_granularity, bool sfb_mn_major) {
  const bool specialize_n = !batched && config.block_m == 128 && config.block_n > 128 &&
                            config.cluster_m * config.cluster_n == 1;
  return {sfb_mn_major ? "cute::UMMA::Major::MN" : "cute::UMMA::Major::K", "0",
          batched || sf_granularity == 32 || specialize_n ? std::to_string(n) : "0",
          batched || sf_granularity == 32 ? std::to_string(k) : "0",
          std::to_string(num_groups),
          std::to_string(config.block_m), std::to_string(config.block_n),
          std::to_string(config.block_k), std::to_string(config.swizzle_a),
          std::to_string(config.swizzle_b), std::to_string(config.swizzle_cd),
          std::to_string(config.stages), std::to_string(config.tma_threads),
          std::to_string(config.math_threads),
          std::to_string(config.cluster_m * config.cluster_n),
          config.cluster_n > 1 ? "true" : "false", std::to_string(num_sms),
          batched ? "GemmType::Batched" : "GemmType::Normal", "cutlass::bfloat16_t",
          "epilogue::transform::EpilogueIdentity", std::to_string(sf_granularity)};
}

std::vector<std::vector<std::string>> deep_gemm_sm90_fp8_variants(
    std::int64_t n, std::int64_t k, std::int64_t num_sms) {
  // M only removes small tiles as it grows. M=1 visits the union of
  // candidates, including layouts that win only at irregular wave counts.
  const Sm90GemmDesc desc{.kernel = Sm90Kernel::k1D2D, .batched = false,
                          .m = 1, .n = n, .k = k, .num_groups = 1,
                          .ab_bytes = 1, .cd_bytes = 2,
                          .num_sms = num_sms, .sf_granularity = 32};
  std::vector<std::vector<std::string>> variants;
  sm90_candidates(desc, [&](const auto& config) {
    for (bool mn_major : {false, true})
      variants.push_back(deep_gemm_sm90_fp8_template_arguments(config, 1, false, n, k, num_sms,
                                                              32, mn_major));
  });
  return variants;
}

}  // namespace qvac_grid
