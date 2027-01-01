#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// A graph replay can change both the active rows and their checkpoint slots.
// Address each packed [layer, slot] with 64-bit offsets, regardless of dtype.
__global__ void track_rows(unsigned char* conv, unsigned char* ssm, Indices slots, const bool* mask,
                           const I* targets, I batch, I capacity, I conv_bytes, I ssm_bytes) {
  const I b = blockIdx.y % batch;
  if (!mask[b]) return;
  const I src = slots[b], dst = targets[b];
  if (src < 0 || src >= capacity || dst < 0 || dst >= capacity || src == dst) return;
  const I layer = blockIdx.y / batch;
  const bool temporal = blockIdx.x & 1;
  const I bytes = temporal ? ssm_bytes : conv_bytes;
  auto* base = (temporal ? ssm : conv) + layer * capacity * bytes;
  const I start = (blockIdx.x / 2) * blockDim.x + threadIdx.x;
  const I step = (gridDim.x / 2) * blockDim.x;
  if (bytes % sizeof(uint4) == 0) {
    auto* words = reinterpret_cast<uint4*>(base);
    const I n = bytes / sizeof(uint4);
    for (I j = start; j < n; j += step) words[dst*n+j] = words[src*n+j];
  } else {
    for (I j = start; j < bytes; j += step) base[dst*bytes+j] = base[src*bytes+j];
  }
}
}  // namespace

void track_mamba(const Tensor& conv, const Tensor& ssm, const Tensor& slots, const Tensor& mask,
                 const Tensor& targets, std::int64_t batch) {
  const c10::cuda::CUDAGuard guard(conv.device());
  same_device(conv, {&ssm, &slots, &mask, &targets});
  const I layers = conv.size(0), capacity = conv.size(1);
  TORCH_CHECK(batch > 0 && layers > 0 && capacity > 0 && layers * batch <= 65535 &&
              ssm.size(0) == layers && ssm.size(1) == capacity && conv.is_contiguous() &&
              ssm.is_contiguous() && slots.numel() >= batch && mask.numel() >= batch &&
              targets.numel() >= batch);
  const I a = conv.nbytes() / (layers * capacity), b = ssm.nbytes() / (layers * capacity);
  const I blocks = std::clamp<I>((std::max(a, b) + 32767) / 32768, 1, 128);
  track_rows<<<dim3(2 * blocks, layers * batch), 256, 0, stream(conv)>>>(
      static_cast<unsigned char*>(conv.data_ptr()), static_cast<unsigned char*>(ssm.data_ptr()),
      Indices(slots), mask.data_ptr<bool>(), targets.data_ptr<I>(), batch, capacity, a, b);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
