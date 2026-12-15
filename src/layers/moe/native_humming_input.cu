// Native instantiations of Humming 0.1.18 weight and activation transforms.
#include "qvac_grid/layers/moe/native_humming.h"

#include <cuda_fp8.h>
#include <humming/kernel/process.cuh>
#include <humming/kernel/process_input.cuh>
#include <humming/kernel/process_mxfp4.cuh>

namespace qvac_grid::humming {
namespace {
template <bool Scatter, int Width>
struct Input {
  using SourceType = __nv_bfloat16;
  using TargetType = Float8E4M3;
  using GroupScaleType = Float32;
  struct Activation {
    static constexpr auto kType = Width == 5120 ? ActivationType::None : ActivationType::BinarySplit;
    CUDA_INLINE static float apply(float a, float b) {
      // Preserve the two BF16 roundings of the unfused SiLU and multiply.
      const float gate = fminf(a, 10.0f);
      const float up = fmaxf(fminf(b, 10.0f), -10.0f);
      const float silu = __bfloat162float(__float2bfloat16_rn(gate * (1.f / (1.f + expf(-gate)))));
      return __bfloat162float(__float2bfloat16_rn(silu * up));
    }
  };
  static constexpr auto kQuantMode = InputQuantizationMode::DynamicGroup;
  static constexpr auto kLayout = Scatter ? ProcessInputLayoutType::Scatter : ProcessInputLayoutType::Normal;
  static constexpr uint32_t kHiddenSize = Width;
  static constexpr uint32_t kScatterWidth = Scatter ? 6 : 1;
  static constexpr uint32_t kQuantGroupSize = 128, kHadamardBlockSize = 1;
  static constexpr bool kUseMMajorInputScale = false, kZeroInvalid = false;
};

template <int Threads, int Columns, bool Separate>
struct Tile {
  static constexpr uint32_t kThreadsPerTask = Threads, kValuesPerThread = Columns / Threads;
  static constexpr uint32_t kTokensPerBlock = 1, kFinalizeTokensPerBlock = 4;
  static constexpr bool kSeparateOutputs = Separate, kUseTilePartition = true, kUsePdl = false;
};

template <bool Scatter, int Width, int Columns, int Threads, bool Separate = false>
const void* input_kernel() {
  return reinterpret_cast<const void*>(&process_input_kernel<Input<Scatter, Width>, Tile<Threads, Columns, Separate>,
                                                            ProcessInputQuantizationPhase::Fused>);
}
}  // namespace

const void* native_quant(bool scatter, int width, int columns, int threads, bool separate) {
  if (separate)
    return scatter && columns == 1024 && threads == 256 ? input_kernel<true, 5120, 1024, 256, true>() : nullptr;
  if (scatter) {
    if (threads == 128 && columns == 2048) return input_kernel<true, 5120, 2048, 128>();
    if (threads == 256 && columns == 1024) return input_kernel<true, 5120, 1024, 256>();
    if (threads == 256 && columns == 2048) return input_kernel<true, 5120, 2048, 256>();
    if (threads == 256 && columns == 4096) return input_kernel<true, 5120, 4096, 256>();
  } else if (width == 5120) {
    if (threads == 128 && columns == 2048) return input_kernel<false, 5120, 2048, 128>();
    if (threads == 256 && columns == 1024) return input_kernel<false, 5120, 1024, 256>();
    if (threads == 256 && columns == 2048) return input_kernel<false, 5120, 2048, 256>();
    if (threads == 256 && columns == 4096) return input_kernel<false, 5120, 4096, 256>();
  } else if (width == 256) {
    if (threads == 32 && columns == 256) return input_kernel<false, 256, 256, 32>();
    if (threads == 64 && columns == 256) return input_kernel<false, 256, 256, 64>();
  } else if (width == 384) {
    if (threads == 32 && columns == 256) return input_kernel<false, 384, 256, 32>();
    if (threads == 64 && columns == 256) return input_kernel<false, 384, 256, 64>();
    if (threads == 64 && columns == 512) return input_kernel<false, 384, 512, 64>();
    if (threads == 96 && columns == 384) return input_kernel<false, 384, 384, 96>();
  } else if (width == 2304) {
    if (threads == 128 && columns == 512) return input_kernel<false, 2304, 512, 128>();
    if (threads == 128 && columns == 1024) return input_kernel<false, 2304, 1024, 128>();
    if (threads == 256 && columns == 1024) return input_kernel<false, 2304, 1024, 256>();
    if (threads == 256 && columns == 2048) return input_kernel<false, 2304, 2048, 256>();
  }
  return nullptr;
}

const void* native_repack(int bits) {
  if (bits == 8) return reinterpret_cast<const void*>(&weight_repack_nk<4, 8, true, false, false, false, 0, true>);
  if (bits == 16) return reinterpret_cast<const void*>(&weight_repack_nk<4, 16, true, false, false, false, 0>);
  return nullptr;
}

const void* native_process_mxfp4() {
  return reinterpret_cast<const void*>(&process_mxfp4_w4a8);
}
}  // namespace qvac_grid::humming
