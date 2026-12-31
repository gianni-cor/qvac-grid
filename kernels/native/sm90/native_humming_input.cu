// Native instantiations of Humming 0.1.18 weight and activation transforms.
#include "qvac_grid/layers/moe/native_humming.h"

#include <cassert>
#include <cuda_fp8.h>
#include <humming/kernel/process.cuh>
#include <humming/kernel/process_input.cuh>
#include <humming/kernel/process_mxfp4.cuh>

namespace qvac_grid::humming {
namespace {
template <int Scatter, int Width, bool Down, int Limit>
struct Input {
  using SourceType = __nv_bfloat16;
  using TargetType = Float8E4M3;
  using GroupScaleType = Float32;
  struct Activation {
    static constexpr auto kType = Down ? ActivationType::BinarySplit : ActivationType::None;
    CUDA_INLINE static float apply(float a, float b) {
      // Preserve the two BF16 roundings of the unfused SiLU and multiply.
      const float gate = fminf(a, float(Limit));
      const float up = fmaxf(fminf(b, float(Limit)), -float(Limit));
      const float silu = __bfloat162float(__float2bfloat16_rn(gate * (1.f / (1.f + expf(-gate)))));
      return __bfloat162float(__float2bfloat16_rn(silu * up));
    }
  };
  static constexpr auto kQuantMode = InputQuantizationMode::DynamicGroup;
  static constexpr auto kLayout = Scatter ? ProcessInputLayoutType::Scatter : ProcessInputLayoutType::Normal;
  static constexpr uint32_t kHiddenSize = Width;
  static constexpr uint32_t kScatterWidth = Scatter ? Scatter : 1;
  static constexpr uint32_t kQuantGroupSize = 128, kHadamardBlockSize = 1;
  static constexpr bool kUseMMajorInputScale = false, kZeroInvalid = false;
};

template <int Threads, int Columns, bool Separate>
struct Tile {
  static constexpr uint32_t kThreadsPerTask = Threads, kValuesPerThread = Columns / Threads;
  static constexpr uint32_t kTokensPerBlock = 1, kFinalizeTokensPerBlock = 4;
  static constexpr bool kSeparateOutputs = Separate, kUseTilePartition = true, kUsePdl = false;
};

template <int Scatter, int Width, int Columns, int Threads, bool Separate, bool Down, int Limit>
const void* input_kernel() {
  return reinterpret_cast<const void*>(&process_input_kernel<Input<Scatter, Width, Down, Limit>, Tile<Threads, Columns, Separate>,
                                                            ProcessInputQuantizationPhase::Fused>);
}
}  // namespace

const void* native_quant(int index) {
  switch (index) {
#include "quant.inc"
    default: return nullptr;
  }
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
