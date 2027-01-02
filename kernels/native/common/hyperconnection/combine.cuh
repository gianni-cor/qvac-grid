#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
template<int H>
__global__ void combine_prefill(const Values8* x, const float* pre, const Values8* gain,
                                Values8* output, I stride, float eps) {
  __shared__ float buf[4];
  const I t = blockIdx.x;
  float ss[H / 1024];
  Values8 vals[H / 1024];
#pragma unroll
  for (int b = 0; b < H / 1024; ++b) {
    const int j = b * 128 + threadIdx.x;
    float sums[8] = {};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      auto v = x[(t * 4 + c) * (H / 8) + j];
#pragma unroll
      for (int i = 0; i < 8; ++i) sums[i] = fmaf(float(v.v[i]), pre[t * stride + c], sums[i]);
    }
    float sq[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[b].v[i] = BF(sums[i]);
      float v = float(vals[b].v[i]);
      sq[i] = v * v;
    }
    ss[b] = reduce8(sq);
  }
  float inv = rsqrtf(fmaf(reduce_stripes(ss, buf), 1.f / H, eps));
#pragma unroll
  for (int b = 0; b < H / 1024; ++b) {
    const int j = b * 128 + threadIdx.x;
    auto w = gain[j];
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[b].v[i] = BF(float(vals[b].v[i]) * inv * float(w.v[i]));
    output[t * (H / 8) + j] = vals[b];
  }
}
template<int H>
__global__ void combine_small(const Values8* x, const float* pre, const Values8* gain,
                              Values8* output, I stride, float eps) {
  const int t = blockIdx.x, j = threadIdx.x;
  __shared__ float squares[(H / 8)], buf[8];
  Values8 vals;
  float sums[8] = {};
  const auto w = gain[j];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    auto v = x[(t * 4 + c) * (H / 8) + j];
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = fmaf(float(v.v[i]), pre[t * stride + c], sums[i]);
  }
  float sq[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vals.v[i] = BF(sums[i]);
    float v = float(vals.v[i]);
    sq[i] = v * v;
  }
  squares[j] = reduce8(sq);
  __syncthreads();
  // Preserve the reduction order of the 256-vector stripes.
  if (j < 256) {
    float sum = squares[j] + squares[j + 256];
#pragma unroll
    for (int offset = 512; offset < H / 8; offset += 256)
      sum += j + offset < H / 8 ? squares[j + offset] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (!(j & 31)) buf[j / 32] = sum;
  }
  __syncthreads();
  float sum = buf[j & 7];
#pragma unroll
  for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
  const float inv = rsqrtf(fmaf(sum, 1.f / H, eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) vals.v[i] = BF(float(vals.v[i]) * inv * float(w.v[i]));
  output[t * (H / 8) + j] = vals;
}
__global__ void combine4(const BF* r, const float* pre, BF* output, int width, I stride) {
  I row = blockIdx.x;
  int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= width) return;
  float y = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) y = fmaf(float(r[(row * 4 + j) * width + i]), pre[row * stride + j], y);
  output[row * width + i] = BF(y);
}
}  // namespace

void hc_combine(const Tensor& x, const Tensor& pre, const Tensor& out, const Tensor& gain, double eps,
                std::int64_t reference_rows) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.size(1) == 4 && x.is_contiguous() && pre.stride(1) == 1 && out.is_contiguous() &&
              out.numel() == x.size(0) * x.size(2) && pre.numel() == x.size(0) * 4);
  if (!x.numel()) return;
  if (gain.defined() && aligned8(x) && aligned8(gain) && aligned8(out) &&
      native_shapes::tensor(x.size(2), [&]<int H>(const auto& policy, bool) {
    same_device(x, {&x, &out, &gain});
    TORCH_CHECK(gain.numel() == H && pre.device() == x.device());
    if ((reference_rows ? reference_rows : x.size(0)) >= policy.prefill_rows)
      combine_prefill<H><<<x.size(0), 128, 0, stream(x)>>>(
          reinterpret_cast<const Values8*>(bf(x)), pre.data_ptr<float>(),
          reinterpret_cast<const Values8*>(bf(gain)), reinterpret_cast<Values8*>(bf(out)), pre.stride(0), eps);
    else combine_small<H><<<x.size(0), H / 8, 0, stream(x)>>>(
        reinterpret_cast<const Values8*>(bf(x)), pre.data_ptr<float>(),
        reinterpret_cast<const Values8*>(bf(gain)), reinterpret_cast<Values8*>(bf(out)), pre.stride(0), eps);
  })) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  combine4<<<dim3(x.size(0), (x.size(2) + 255) / 256), 256, 0, stream(x)>>>(
      bf(x), pre.data_ptr<float>(), bf(out), x.size(2), pre.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (gain.defined()) norm(out, gain, out, eps);
}
}  // namespace qvac_grid::native_moe
