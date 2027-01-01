#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// DSpark only consumes the compact window. Derive indices directly from
// the request and its valid suffix to avoid an offsets allocation.
__global__ void window_ids(const int* lens, const I* requests, const I* valid, const int* table, const I* map,
                           const I* loc, int* output, int* lengths, int block, int window, int width, I pitch,
                           I rows, I capacity, I slots) {
  const I t = blockIdx.x, first = t / block * block, req = requests[first];
  const I prefix = I(lens[first]) - 1;
  int n = 0;
  if (req >= 0 && req < rows && req < slots && prefix > 0 && prefix <= pitch) {
    I avail = prefix - valid[req];
    if (avail > 0)
      n = int(prefix < avail ? (prefix < window ? prefix : window) : (avail < window ? avail : window));
  }
  if (!threadIdx.x) lengths[t] = n + block;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    I full = j < n ? table[req * pitch + prefix - n + j] : j < n + block ? loc[first + j - n] : -1;
    output[t * width + j] = full >= 0 && full < capacity ? int(map[full]) : -1;
  }
}
}  // namespace

void dspark_window(const Tensor& lens, const Tensor& requests, const Tensor& valid, const Tensor& table,
                   const Tensor& map, const Tensor& loc, const Tensor& output, const Tensor& lengths,
                   int block, int window) {
  const c10::cuda::CUDAGuard guard(table.device());
  TORCH_CHECK(requests.numel() >= lens.numel() && loc.numel() >= lens.numel());
  if (!lens.numel()) return;
  window_ids<<<lens.numel(), 256, 0, stream(table)>>>(
      lens.data_ptr<int>(), requests.data_ptr<I>(), valid.data_ptr<I>(), table.data_ptr<int>(),
      map.data_ptr<I>(), loc.data_ptr<I>(), output.data_ptr<int>(), lengths.data_ptr<int>(), block, window,
      output.size(1), table.stride(0), table.size(0), map.numel(), valid.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
