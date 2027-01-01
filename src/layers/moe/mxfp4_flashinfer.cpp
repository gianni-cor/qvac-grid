#include "qvac_grid/kernels/kernel_entry.h"
#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/layers/moe/flashinfer_moe_tactics.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tensor_bridge.h"
#include <c10/cuda/CUDAGuard.h>
#include <stdexcept>

namespace qvac_grid {
void validate_mxfp4_flashinfer_dimensions(int64_t hidden, int64_t intermediate) {
  if (hidden <= 0 || intermediate <= 0 || hidden % 128 || intermediate % 128)
    throw std::invalid_argument(
        "Mxfp4FlashinferCutlassMoEMethod requires hidden_size and "
        "intermediate_size_per_partition to be multiples of 128 "
        "(got hidden=" + std::to_string(hidden) +
        ", intermediate=" + std::to_string(intermediate) + ").");
}

at::Tensor interleave_mxfp4_scales(const at::Tensor& source) {
  if (source.dim() != 3 || source.scalar_type() != at::kFloat8_e8m0fnu ||
      source.size(1) % 64 || source.size(2) % 4)
    throw std::invalid_argument("FlashInfer MXFP4: expected E8M0 [E,N,K/32], N%64=K%128=0");
  const auto e = source.size(0), n = source.size(1), k = source.size(2);
  return source.view(at::kByte).reshape({e, n / 64, 4, 16, k / 4, 4})
      .permute({0, 1, 4, 3, 2, 5}).contiguous()
      .reshape({e, n / 64, k / 4, 16, 16});
}

struct Mxfp4FlashinferCutlassMoEMethod::Impl {
  struct QuantInfo : MoeQuantInfo {
    at::Tensor w13, w2, s13, s2;
  };
  Mxfp4MoeWeights weights;
  const PackageKernels& kernels;
  int64_t tp_size, tp_rank;
  std::unique_ptr<MoeRunner> runner;
  std::unique_ptr<FlashinferMoeTactics> tactics;
  at::Tensor limit;
  bool pdl = false;

  Impl(Mxfp4MoeWeights w, const PackageKernels& k, int64_t size, int64_t rank)
      : weights(std::move(w)), kernels(k), tp_size(size), tp_rank(rank) {
    // Checkpoints may store packed E2M1 bytes as signed int8. Viewing them as
    // uint8 keeps those bits; this is a storage reinterpretation, not a
    // conversion of the packed FP4 values.
    if (weights.w13.scalar_type() == at::kChar)
      weights.w13 = weights.w13.view(at::kByte);
    if (weights.w2.scalar_type() == at::kChar)
      weights.w2 = weights.w2.view(at::kByte);
  }

  StandardCombineInput forward(const StandardDispatchOutput& input,
                               const QuantInfo& q, const MoeRunnerConfig& c) {
  throw std::invalid_argument("FlashInfer MXFP4 requires a runtime-compiled module");
  }
};

Mxfp4FlashinferCutlassMoEMethod::Mxfp4FlashinferCutlassMoEMethod(
    Mxfp4MoeWeights weights, const PackageKernels& kernels, int64_t size, int64_t rank)
    : impl_(std::make_unique<Impl>(std::move(weights), kernels, size, rank)) {}
Mxfp4FlashinferCutlassMoEMethod::Mxfp4FlashinferCutlassMoEMethod() = default;
Mxfp4FlashinferCutlassMoEMethod::~Mxfp4FlashinferCutlassMoEMethod() = default;

void Mxfp4FlashinferCutlassMoEMethod::create_weights(FusedMoE& layer) {
  if (!impl_) {
    const auto& b = layer.method_config();
    if (!b.kernels) throw std::invalid_argument("FlashInfer MXFP4: kernel package is missing");
    impl_ = std::make_unique<Impl>(b.mxfp4, *b.kernels, b.tp_size, b.tp_rank);
  }
  const auto& c = layer.config();
  validate_mxfp4_flashinfer_dimensions(c.hidden_size, c.intermediate_size_per_partition);
  if (c.num_local_experts != c.num_experts || c.activation != "silu" ||
      !c.is_gated || c.apply_router_weight_on_input || c.silu_mul_keep_fp32 ||
      c.num_fused_shared_experts || c.routed_scaling_factor ||
      impl_->tp_size <= 0 || impl_->tp_rank < 0 || impl_->tp_rank >= impl_->tp_size)
    throw std::invalid_argument("FlashInfer MXFP4: unsupported dimensions, routing or placement");
  const auto& w = impl_->weights;
  const auto e = c.num_experts, h = c.hidden_size, i = c.intermediate_size_per_partition;
  if (!w.w13.is_cuda() || w.w13.scalar_type() != at::kByte ||
      w.w2.scalar_type() != at::kByte ||
      w.s13.scalar_type() != at::kFloat8_e8m0fnu ||
      w.s2.scalar_type() != at::kFloat8_e8m0fnu ||
      w.w13.sizes() != at::IntArrayRef({e, 2*i, h/2}) ||
      w.w2.sizes() != at::IntArrayRef({e, h, i/2}) ||
      w.s13.sizes() != at::IntArrayRef({e, 2*i, h/32}) ||
      w.s2.sizes() != at::IntArrayRef({e, h, i/32}) ||
      w.w2.device() != w.w13.device() || w.s13.device() != w.w13.device() ||
      w.s2.device() != w.w13.device())
    throw std::invalid_argument("FlashInfer MXFP4: invalid packed expert tensors");
}

void Mxfp4FlashinferCutlassMoEMethod::create_moe_runner(
    FusedMoE&, const MoeRunnerConfig& c) {
  throw std::invalid_argument("FlashInfer MXFP4 requires a runtime-compiled module");
}

void Mxfp4FlashinferCutlassMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  auto& p = *impl_;
  c10::cuda::CUDAGuard guard(p.weights.w13.device());
  tensor_bridge::StreamScope stream(p.weights.w13.device());
  auto interleave = p.kernels.kernel_function(
      "fused_moe_mxfp4", "interleave_moe_weights_for_sm90_mixed_gemm");
  auto pack = [&](const at::Tensor& source) {
    auto in = source.contiguous(), out = at::empty_like(in);
    tensor_bridge::DlView a(in), b(out);
    grid_kernel::invoke(interleave, a.view(), b.view(), int64_t{1});
    return out;
  };
  auto swap = [](const at::Tensor& x) {
    auto halves = x.chunk(2, 1);
    return at::cat({halves[1], halves[0]}, 1);
  };
  layer.w13_weight = pack(swap(p.weights.w13));
  layer.w2_weight = pack(p.weights.w2);
  layer.w13_weight_scale = interleave_mxfp4_scales(swap(p.weights.s13.view(at::kByte))
                                                   .view(at::kFloat8_e8m0fnu));
  layer.w2_weight_scale = interleave_mxfp4_scales(p.weights.s2);
  p.weights = {};
}
StandardCombineInput Mxfp4FlashinferCutlassMoEMethod::apply(
    FusedMoE& layer, const StandardDispatchOutput& input) {
  Impl::QuantInfo q;
  q.w13 = layer.w13_weight;
  q.w2 = layer.w2_weight;
  q.s13 = layer.w13_weight_scale;
  q.s2 = layer.w2_weight_scale;
  return impl_->runner->run(input, q);
}
} // namespace qvac_grid
