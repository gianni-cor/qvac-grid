#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
template <class T>
__global__ void quant_groups(const T* in, __nv_fp8_e4m3* out, float* scales, int group, I n, bool round) {
  const I row = I(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= n) return;
  const int lane = threadIdx.x % 32;
  float amax = 1.e-4f;
  for (int i = lane; i < group; i += 32) amax = fmaxf(amax, fabsf(float(in[row * group + i])));
#pragma unroll
  for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
  float s = amax * (1.f / 448.f);
  if (round) s = exp2f(ceilf(log2f(s)));
  if (!lane) scales[row] = s;
  for (int i = lane; i < group; i += 32) {
    const I j = row * group + i;
    out[j] = __nv_fp8_e4m3(__fdiv_rn(float(in[j]), s));
  }
}
}  // namespace

void quantize(const Tensor& x, const Tensor& out, const Tensor& scales, int group, bool round) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(group > 0 && x.numel() == scales.numel() * group && out.numel() == x.numel() &&
              x.is_contiguous() && scales.is_contiguous() && out.is_contiguous() &&
              scales.device() == x.device() && out.device() == x.device());
  if (!x.numel()) return;
  auto dst = reinterpret_cast<__nv_fp8_e4m3*>(out.data_ptr<at::Float8_e4m3fn>());
  auto launch = [&](auto src) {
    quant_groups<<<(scales.numel() + 7) / 8, 256, 0, stream(x)>>>(src, dst, scales.data_ptr<float>(), group,
                                                                  scales.numel(), round);
  };
  if (x.scalar_type() == at::kFloat)
    launch(x.data_ptr<float>());
  else if (x.scalar_type() == at::kHalf)
    launch(reinterpret_cast<__half*>(x.data_ptr<at::Half>()));
  else
    launch(bf(x));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
