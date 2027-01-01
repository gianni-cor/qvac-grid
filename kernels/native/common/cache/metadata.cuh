#pragma once

#include "../native_cuda_utils.cuh"

namespace qvac_grid::native_cuda {
namespace {
template<class T>
__global__ void copy_kv(const int* table, I stride, Index requests, Index lengths,
                        const int* cu, T* out, Index starts, bool has_starts) {
  int b = blockIdx.x;
  I start = requests[b] * stride + (has_starts ? starts[b] : 0);
  I length = lengths[b], base = cu[b];
  for (I j = blockIdx.y * blockDim.x + threadIdx.x; j < length; j += gridDim.y * blockDim.x)
    out[base + j] = table[start + j];
}

__global__ void pages_kernel(const int* table, I row_stride, I col_stride, Index requests,
                             I request_stride, Index lengths, I length_stride,
                             int* cache, I cache_stride, int* cu, I cu_stride,
                             int* pages, I row, I col, int width, int page) {
  int b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
  if (!b && !c) {
    int acc = 0;
    for (int i = 0; i < gridDim.x; ++i) {
      int n = lengths[i * length_stride];
      cache[i * cache_stride] = n;
      cu[i * cu_stride] = acc;
      acc += n;
    }
    cu[gridDim.x * cu_stride] = acc;
  }
  if (c < width && I(c) * page < lengths[b * length_stride])
    pages[b * row + c * col] = table[requests[b * request_stride] * row_stride + c * page * col_stride] / page;
}
}  // namespace

void kv_indices(const Tensor& table, const Tensor& requests, const Tensor& lengths,
                const Tensor& indptr, const Tensor& output, const Tensor& starts, int blocks) {
  dim3 grid(requests.numel(), blocks);
  auto launch = [&](auto* out) {
    copy_kv<<<grid, 256, 0, stream(table)>>>(table.data_ptr<int>(), table.stride(0),
        Index(requests), Index(lengths), indptr.data_ptr<int>(), out,
        Index(starts.defined() ? starts : lengths), starts.defined());
  };
  if (output.scalar_type() == at::kInt) launch(output.data_ptr<int>());
  else launch(output.data_ptr<I>());
  check();
}
void decode_metadata(const Tensor& table, const Tensor& requests, const Tensor& lengths,
                     const Tensor& cache_lengths, const Tensor& cu, const Tensor& pages, int page) {
  if (!requests.numel()) return;
  pages_kernel<<<dim3(requests.numel(), std::max(1, tiles(pages.size(1), 256))), 256, 0, stream(table)>>>(
      table.data_ptr<int>(), table.stride(0), table.stride(1), Index(requests), requests.stride(0),
      Index(lengths), lengths.stride(0), cache_lengths.data_ptr<int>(), cache_lengths.stride(0),
      cu.data_ptr<int>(), cu.stride(0), pages.data_ptr<int>(), pages.stride(0), pages.stride(1),
      pages.size(1), page);
  check();
}
}  // namespace qvac_grid::native_cuda
