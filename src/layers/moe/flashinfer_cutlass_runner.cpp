#include "qvac_grid/kernels/kernel_entry.h"
#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include "qvac_grid/layers/moe/flashinfer_cutlass_runner.h"

#include <c10/cuda/CUDAGuard.h>
#include <dlfcn.h>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tensor_bridge.h"

namespace qvac_grid {
namespace {
bool is_arch_support_pdl(int device) {
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major >= 9;
}

constexpr std::int64_t kGroup = 16;
// TensorRT-LLM ActivationType::Swiglu (cutlass_kernels/include/common.h).
constexpr std::int64_t kSwigluActivation = 3;

std::int64_t round_up(std::int64_t value, std::int64_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

}  // namespace

// Pad rows to 128 and columns to 4, then interleave as
// [B, M/128, 4, 32, K/4, 4] -> permute(0, 1, 4, 3, 2, 5).
at::Tensor swizzle_nvfp4_block_scale(const at::Tensor& scale) {
  if (scale.dim() != 3 || scale.scalar_type() != at::kFloat8_e4m3fn) {
    throw std::invalid_argument("NVFP4 block scale must be FP8 [E, M, K/16]");
  }
  const std::int64_t experts = scale.size(0);
  const std::int64_t rows = scale.size(1);
  const std::int64_t columns = scale.size(2);
  const std::int64_t padded_rows = round_up(rows, 128);
  const std::int64_t padded_columns = round_up(columns, 4);
  at::Tensor padded = at::zeros(
      {experts, padded_rows, padded_columns}, scale.options().dtype(at::kByte));
  padded.narrow(1, 0, rows).narrow(2, 0, columns).copy_(scale.view(at::kByte));
  return padded
      .view({experts, padded_rows / 128, 4, 32, padded_columns / 4, 4})
      .permute({0, 1, 4, 3, 2, 5})
      .contiguous()
      .view({experts, padded_rows, padded_columns}).view(scale.scalar_type());
}

namespace {
void* load_symbol(void* module, const char* name) {
  dlerror();
  void* symbol = dlsym(module, name);
  if (const char* error = dlerror(); error != nullptr) {
    throw std::runtime_error(
        std::string("missing FlashInfer fused-MoE symbol ") + name + ": " +
        error);
  }
  return symbol;
}

}  // namespace

FlashinferCutlassRunner::FlashinferCutlassRunner(
    TorchCheckpoint& checkpoint,
    std::string layer_prefix,
    std::string fused_moe_module_path,
    const at::Device& device,
    std::int64_t first_expert,
    std::int64_t num_experts,
    const MoeRunnerConfig& config, ModelWeights* weights)
    : hidden_(config.hidden_size), intermediate_(config.intermediate_size_per_partition),
      topk_(config.top_k), device_(device),
      first_expert_(first_expert),
      num_experts_(num_experts),
      total_experts_(config.num_experts),
      pdl_supported_(device.is_cuda() && is_arch_support_pdl(device.index())) {
  throw std::invalid_argument("FlashInfer CUTLASS MoE requires a runtime-compiled module");
}

FlashinferCutlassRunner::~FlashinferCutlassRunner() {
}

void FlashinferCutlassRunner::ensure_workspace(std::int64_t rows) {
  throw std::invalid_argument("FlashInfer CUTLASS MoE requires a runtime-compiled module");
}

at::Tensor FlashinferCutlassRunner::forward(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& /*local_topk_ids*/,
    const at::Tensor& global_topk_ids) {
  throw std::invalid_argument("FlashInfer CUTLASS MoE requires a runtime-compiled module");
}

at::Tensor FlashinferCutlassRunner::dequantize_expert(
    const at::Tensor& packed,
    const at::Tensor& block_scale,
    double global_scale) const {
  // E2M1 magnitudes indexed by the three low code bits; bit 3 is the sign.
  static const float kMagnitudes[8] = {0.0F, 0.5F, 1.0F, 1.5F,
                                       2.0F, 3.0F, 4.0F, 6.0F};
  const at::Tensor table =
      at::tensor(std::vector<float>(kMagnitudes, kMagnitudes + 8),
                 at::TensorOptions().dtype(at::kFloat))
          .to(packed.device());
  const at::Tensor bytes = packed.to(at::kInt);
  const at::Tensor low = at::bitwise_and(bytes, 0xF);
  const at::Tensor high = at::bitwise_right_shift(bytes, 4);
  auto decode = [&](const at::Tensor& code) {
    const at::Tensor magnitude =
        table.index_select(0, at::bitwise_and(code, 0x7).flatten())
            .view(code.sizes());
    const at::Tensor sign = at::where(
        at::bitwise_and(code, 0x8).ne(0),
        at::full_like(magnitude, -1.0F), at::full_like(magnitude, 1.0F));
    return magnitude * sign;
  };
  // Element 2i lives in the low nibble and 2i+1 in the high nibble.
  at::Tensor values =
      at::stack({decode(low), decode(high)}, -1).flatten(1);
  const at::Tensor scales = block_scale.to(at::kFloat)
                                .repeat_interleave(kGroup, 1)
                                .narrow(1, 0, values.size(1));
  return values * scales * global_scale;
}

namespace {

// Models the kernel's NVFP4 activation quantization: per 16-element block,
// sf = fp8(amax / 6 * global), x -> e2m1(x * global / sf), dequant = x_q * sf /
// global, where global = 1 / input_scale.
at::Tensor fake_quantize_nvfp4(const at::Tensor& values, double global_scale) {
  const std::int64_t rows = values.size(0);
  const std::int64_t columns = values.size(1);
  const at::Tensor blocks = values.to(at::kFloat).view({rows, columns / kGroup, kGroup});
  const at::Tensor amax = std::get<0>(blocks.abs().max(-1, true));
  const at::Tensor scale =
      (amax / 6.0 * global_scale).to(at::kFloat8_e4m3fn).to(at::kFloat);
  const at::Tensor safe_scale = at::where(scale == 0, at::ones_like(scale), scale);
  const at::Tensor scaled = blocks * (global_scale / safe_scale);
  static const float kGrid[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  const at::Tensor grid =
      at::tensor(std::vector<float>(kGrid, kGrid + 8),
                 at::TensorOptions().dtype(at::kFloat))
          .to(values.device());
  const at::Tensor magnitude = scaled.abs().clamp_max(6.0);
  const at::Tensor nearest =
      (magnitude.unsqueeze(-1) - grid).abs().argmin(-1);
  const at::Tensor quantized =
      grid.index_select(0, nearest.flatten()).view(magnitude.sizes()) *
      at::sign(scaled);
  return (quantized * (safe_scale / global_scale)).view({rows, columns});
}

}  // namespace

at::Tensor FlashinferCutlassRunner::reference(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& /*local_topk_ids*/,
    const at::Tensor& global_topk_ids) const {
  at::Tensor output = at::zeros(
      hidden_states.sizes(), hidden_states.options().dtype(at::kFloat));
  const at::Tensor ids_cpu = global_topk_ids.to(at::kCPU).to(at::kLong);
  const at::Tensor weights_cpu = topk_weights.to(at::kCPU).to(at::kFloat);
  const at::Tensor gate_scale_2 = w13_weight_scale_2_.to(at::kCPU);
  const at::Tensor down_scale_2 = w2_weight_scale_2_.to(at::kCPU);
  for (std::int64_t row = 0; row < hidden_states.size(0); ++row) {
    for (std::int64_t choice = 0; choice < global_topk_ids.size(1); ++choice) {
      const std::int64_t expert = ids_cpu.index({row, choice}).item<std::int64_t>();
      if (expert < first_expert_ || expert >= first_expert_ + num_experts_) {
        continue;
      }
      const std::int64_t local = expert - first_expert_;
      const at::Tensor w13 = dequantize_expert(
          w13_packed_.select(0, local), w13_block_scale_.select(0, local),
          gate_scale_2[local].item<float>());
      const at::Tensor w2 = dequantize_expert(
          w2_packed_.select(0, local), w2_block_scale_.select(0, local),
          down_scale_2[local].item<float>());
      const at::Tensor input = fake_quantize_nvfp4(
          hidden_states.select(0, row).unsqueeze(0), 1.0 / w13_input_scale_);
      const at::Tensor first =
          at::matmul(input, w13.transpose(0, 1)).squeeze(0);
      // w13 rows are [up; gate]; the diagnostic swap evaluates the other
      // convention.
      const at::Tensor up_half = first.narrow(
          0, reference_swap_gate_up_ ? intermediate_ : 0, intermediate_);
      const at::Tensor gate_half = first.narrow(
          0, reference_swap_gate_up_ ? 0 : intermediate_, intermediate_);
      const at::Tensor activated = at::silu(gate_half) * up_half;
      const at::Tensor intermediate = fake_quantize_nvfp4(
          activated.unsqueeze(0), 1.0 / w2_input_scale_);
      const at::Tensor value =
          at::matmul(intermediate, w2.transpose(0, 1)).squeeze(0);
      output.select(0, row).add_(
          value * weights_cpu.index({row, choice}).item<float>());
    }
  }
  return output.to(hidden_states.scalar_type());
}

}  // namespace qvac_grid

namespace qvac_grid {
void FlashinferCutlassRunner::bind_weights(FusedMoE& layer) const {
  layer.w13_weight = w13_packed_;
  layer.w2_weight = w2_packed_;
  layer.w13_weight_scale = w13_block_scale_;
  layer.w2_weight_scale = w2_block_scale_;
}
} // namespace qvac_grid
