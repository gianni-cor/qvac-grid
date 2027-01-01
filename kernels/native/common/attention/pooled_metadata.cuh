#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// Verify-mode sequence scans and physical-page metadata. Grid bounds
// stay fixed under graph replay, while lengths live on the device.
__global__ void pooled_tables(const int* seq, const I* requests, const int* table, int* full, int* cu,
                              int* pages, int* expanded, int* dsa, int* sum, int* real, int batch, int n,
                              int width, int pool, int topk, int splits, I stride, I req_stride, I pitch,
                              I page_stride, I real_stride, I max_request, bool verify) {
  if (!blockIdx.x) {
    if (threadIdx.x) return;
    cu[0] = sum[0] = 0;
    int a = 0, b = 0;
    for (int i = 0; i < batch; ++i) {
      // Verify supplies the prefix length. Decode already includes its one token.
      int base = seq[i * stride] - (verify ? 0 : 1);
      full[i] = base + n;
      cu[i + 1] = (a += base + n);
      for (int j = 0; j < n; ++j) {
        const int row = i * n + j, len = base + j + 1, history = len / pool * pool;
        expanded[row] = len;
        dsa[row] = min(topk, history) + len - history;
        sum[row + 1] = (b += dsa[row]);
      }
    }
    return;
  }
  I row = (blockIdx.x - 1) / splits, i = row / n, req = requests[i * req_stride];
  if (req < 0 || req >= max_request) return;
  int end = min(width, ((seq[i * stride] + (verify ? n : 0) + 127) / 128) * 128);
  for (int j = ((blockIdx.x - 1) % splits) * 128 + threadIdx.x; j < end; j += splits * 128) {
    int v = table[req * pitch + j];
    pages[row * page_stride + j] = v;
    if (!(j % 64)) real[row * real_stride + j / 64] = v / 64;
  }
}
}  // namespace

void dsa_pooled_metadata(const Tensor& seq, const Tensor& requests, const Tensor& table, const Tensor& full,
                const Tensor& cu, const Tensor& pages, const Tensor& expanded, const Tensor& dsa,
                const Tensor& sum, const Tensor& real, int batch, int n, int pool, int topk, int splits, bool verify) {
  const c10::cuda::CUDAGuard guard(seq.device());
  const auto rows = batch * n;
  TORCH_CHECK(table.stride(1) == 1 && pages.stride(1) == 1 && real.stride(1) == 1 && pages.size(0) >= rows &&
              real.size(0) >= rows && table.size(1) >= pages.size(1) && real.size(1) * 64 >= pages.size(1) &&
              pool > 0 && full.numel() >= batch && cu.numel() > batch && expanded.numel() >= rows &&
              dsa.numel() >= rows && sum.numel() > rows);
  TORCH_CHECK(n > 0 && (verify || n == 1));
  pooled_tables<<<1 + rows * splits, 128, 0, stream(seq)>>>(
      seq.data_ptr<int>(), requests.data_ptr<I>(), table.data_ptr<int>(), full.data_ptr<int>(),
      cu.data_ptr<int>(), pages.data_ptr<int>(), expanded.data_ptr<int>(), dsa.data_ptr<int>(),
      sum.data_ptr<int>(), real.data_ptr<int>(), batch, n, pages.size(1), pool, topk, splits, seq.stride(0),
      requests.stride(0), table.stride(0), pages.stride(0), real.stride(0), table.size(0), verify);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
