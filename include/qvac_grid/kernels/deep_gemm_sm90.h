#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qvac_grid {

// Configuration the sgl-deep-gemm SM90 heuristic (get_best_config over
// SM90ArchSpec) picks for a K-major GEMM with BF16 output,
// D[m,n] = A[m,k] @ B[n,k]^T, per group.
struct DeepGemmSm90GemmConfig {
  std::int64_t block_m{};
  std::int64_t block_n{};
  std::int64_t block_k{};
  std::int64_t cluster_m{};
  std::int64_t cluster_n{};
  std::int64_t swizzle_a{};
  std::int64_t swizzle_b{};
  std::int64_t swizzle_cd{};
  std::int64_t stages{};
  std::int64_t shared_bytes{};
  std::int64_t tma_threads{};
  std::int64_t math_threads{};
};
// The BF16 NT GEMM without scale factors (GemmType::Normal).
[[nodiscard]] DeepGemmSm90GemmConfig deep_gemm_sm90_bf16_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_sms);
// The 1D2D block-FP8 GEMM: GemmType::Normal for fp8_gemm_nt
// (num_groups 1), GemmType::Batched for fp8_einsum's batched GEMM.
// sf_granularity=32 is supported only for dense, non-batched GEMM.
[[nodiscard]] DeepGemmSm90GemmConfig deep_gemm_sm90_fp8_config(
    std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t num_groups,
    bool batched, std::int64_t num_sms, std::int64_t sf_granularity = 128);
// sm90_fp8_gemm_1d2d_impl's template arguments for `config` (128-element
// or 32-element scale blocks). `sfb_mn_major` is the B scales' layout: the
// kernel reads them K-major (contiguous) or MN-major (contiguous after
// transposing), as the call's scale tensor is stored.
[[nodiscard]] std::vector<std::string> deep_gemm_sm90_fp8_template_arguments(
    const DeepGemmSm90GemmConfig& config, std::int64_t num_groups, bool batched,
    std::int64_t n, std::int64_t k, std::int64_t num_sms,
    std::int64_t sf_granularity = 128, bool sfb_mn_major = false);

constexpr std::int64_t kSm90SharedCapacity = 232448;  // SM90ArchSpec::smem_capacity

std::int64_t deep_gemm_swizzle_mode(std::int64_t block, std::int64_t element_bytes);

// All legal FP8 block-32 tiles for any positive row count.
std::vector<std::vector<std::string>> deep_gemm_sm90_fp8_variants(
    std::int64_t n, std::int64_t k, std::int64_t num_sms);

}  // namespace qvac_grid
