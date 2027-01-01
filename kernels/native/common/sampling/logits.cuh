#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
__global__ void scale_logits(float* logits, const float* scale, int count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float x = logits[i];
  // Triton lowers the positive branch to div.full.f32.
  logits[i] = x < 0.f ? x * scale[i] : __fdividef(x, scale[i]);
}

template<class T>
__global__ void mask_logits(T* logits, const int* mask, I columns, I words, I count) {
  const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const I col = i % columns;
  if (col / 32 < words && !(mask[i / columns * words + col / 32] & (1u << (col % 32))))
    logits[i] = T(-CUDART_INF_F);
}
}  // namespace

void apply_scaling_penalties(Tensor& logits, const Tensor& scaling) {
  const c10::cuda::CUDAGuard guard(logits.device());
  scale_logits<<<(logits.numel() + 255) / 256, 256, 0, stream(logits)>>>(
      logits.data_ptr<float>(), scaling.data_ptr<float>(), logits.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void apply_token_mask(Tensor& logits, const Tensor& mask) {
  auto launch = [&]<class T>() {
    mask_logits<<<(logits.numel() + 255) / 256, 256, 0, stream(logits)>>>(
        logits.data_ptr<T>(), mask.data_ptr<int>(), logits.size(1), mask.size(1), logits.numel());
  };
  if (logits.scalar_type() == at::kFloat) launch.template operator()<float>();
  else if (logits.scalar_type() == at::kHalf) launch.template operator()<at::Half>();
  else launch.template operator()<at::BFloat16>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
