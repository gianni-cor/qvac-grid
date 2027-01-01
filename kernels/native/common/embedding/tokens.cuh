#pragma once

#include "../native_cuda_utils.cuh"

namespace qvac_grid::native_cuda {
namespace {
__global__ void embed(Index ids, const BF* w, BF* out, I width, I stride,
                      I first, I end, I pad, I added_first, I added_end) {
  I id = ids[blockIdx.x];
  I local = id >= first && id < end ? id - first :
      id >= added_first && id < added_end ? id - added_first + end - first + pad : -1;
  I col = blockIdx.y * 1024 + threadIdx.x;
  #pragma unroll
  for (int j = 0; j < 4; ++j, col += 256)
    if (col < width) out[blockIdx.x * width + col] = local >= 0 ? w[local * stride + col] : BF(0.f);
}

__global__ void cast_rows(const BF* in, float* out, I width, I stride) {
  I col = blockIdx.x * 1024 + threadIdx.x;
  #pragma unroll
  for (int j = 0; j < 4; ++j, col += 256)
    if (col < width) out[blockIdx.y * width + col] = float(in[blockIdx.y * stride + col]);
}

__global__ void multiply(BF* x, const BF* gate, I count) {
  I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) x[i] = BF(float(x[i]) * sigmoid(float(gate[i])));
}
}  // namespace

void embedding(const Tensor& ids, const Tensor& weight, const Tensor& out,
               long first, long end, long pad, long added_first, long added_end) {
  if (!ids.numel()) return;
  embed<<<dim3(ids.numel(), tiles(out.size(1), 1024)), 256, 0, stream(ids)>>>(
      Index(ids), bf(weight), bf(out), out.size(1), weight.stride(0), first, end, pad,
      added_first, added_end);
  check();
}
void cast_logits(const Tensor& input, const Tensor& out) {
  if (!input.numel()) return;
  I cols = input.is_contiguous() ? input.numel() : input.size(1);
  cast_rows<<<dim3(tiles(cols, 1024), input.numel() / cols), 256, 0, stream(input)>>>(
      bf(input), out.data_ptr<float>(), cols, input.is_contiguous() ? cols : input.stride(0));
  check();
}
void sigmoid_mul(const Tensor& x, const Tensor& gate) {
  if (!x.numel()) return;
  multiply<<<tiles(x.numel(), 256), 256, 0, stream(x)>>>(bf(x), bf(gate), x.numel());
  check();
}
}  // namespace qvac_grid::native_cuda
