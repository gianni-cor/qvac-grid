#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
template <bool Layer, bool Add>
__global__ void normalize(const BF* in, const BF* gain, const float* gamma, const float* bias, BF* residual,
                          BF* out, int width, I stride, I out_stride, float eps) {
  __shared__ float partial[8];
  const I row = blockIdx.x;
  in += row * stride;
  out += row * out_stride;
  if constexpr (Add) residual += row * width;
  float mean = 0;
  if constexpr (Layer) {
    for (int j = threadIdx.x; j < width; j += blockDim.x) mean += float(in[j]);
    mean = row_sum(mean, partial) / width;
  }
  float sum = 0;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    float x = float(in[j]) - mean;
    if constexpr (Add) x += float(residual[j]);
    sum = fmaf(x, x, sum);
  }
  const float inv = rsqrtf(row_sum(sum, partial) / width + eps);
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    float x = float(in[j]) - mean;
    if constexpr (Add) {
      x += float(residual[j]);
      residual[j] = BF(x);
    }
    if constexpr (Layer)
      out[j] = BF(fmaf(x * inv, gamma[j], bias[j]));
    else
      out[j] = BF(x * inv * float(gain[j]));
  }
}

// Match the FlashInfer row layout for the DeepSeek hidden and
// query projections. Each lane accumulates its 8-element vectors
// in increasing order before reducing across the participating warps.
template<int Width, int threads>
__global__ void rms_striped(const Values8* in, const Values8* gain, Values8* out,
                            I stride, I out_stride, float eps) {
  static_assert((threads == 32 || threads == 64) && Width % (8 * threads) == 0);
  constexpr int count = Width / (threads * 8);
  __shared__ float partial[2];
  const int j = threadIdx.x;
  Values8 vals[count];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < count; ++i) {
    vals[i] = in[I(blockIdx.x) * stride + i * threads + j];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float v = float(vals[i].v[p]);
      sum = fmaf(v, v, sum);
    }
  }
  sum = warp_sum(sum);
  if constexpr (threads == 64) {
    if (!(j & 31)) partial[j / 32] = sum;
    __syncthreads();
    sum = partial[0] + partial[1];
  }
  const float inv = rsqrtf(__fdiv_rn(sum, float(Width)) + eps);
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const auto w = gain[i * threads + j];
#pragma unroll
    for (int p = 0; p < 8; ++p) vals[i].v[p] = BF(float(vals[i].v[p]) * inv * float(w.v[p]));
    out[I(blockIdx.x) * out_stride + i * threads + j] = vals[i];
  }
}

// Single-pass RMSNorm for aligned rows. Load one 16-byte vector
// per thread before the reduction, including for in-place output.
__global__ void rms_vectors(const Values8* in, const Values8* gain, Values8* out,
                            int width, I stride, I out_stride, float eps) {
  __shared__ float partial[32];
  const int j = threadIdx.x;
  auto x = in[I(blockIdx.x) * stride + j];
  const auto w = gain[j];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum = fmaf(float(x.v[i]), float(x.v[i]), sum);
  const float inv = rsqrtf(row_sum(sum, partial) / width + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x.v[i] = BF(float(x.v[i]) * inv * float(w.v[i]));
  out[I(blockIdx.x) * out_stride + j] = x;
}
}  // namespace

void norm(const Tensor& x, const Tensor& w, const Tensor& out, double eps, const Tensor& residual,
          const Tensor& bias) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && out.sizes() == x.sizes() && out.stride(1) == 1 &&
              w.numel() == x.size(1) && w.is_contiguous() && w.device() == x.device() &&
              out.device() == x.device());
  const int width = x.size(1);
  if (!x.numel()) return;
  const int threads = native_shapes::norm_threads(width);
  if (bias.defined()) {
    TORCH_CHECK(!residual.defined() && bias.numel() == width && bias.is_contiguous() &&
                bias.device() == x.device());
    normalize<true, false><<<x.size(0), threads, 0, stream(x)>>>(bf(x), nullptr, w.data_ptr<float>(),
                                                                 bias.data_ptr<float>(), nullptr, bf(out),
                                                                 width, x.stride(0), out.stride(0), eps);
  } else if (residual.defined()) {
    TORCH_CHECK(residual.is_contiguous() && residual.sizes() == x.sizes() && residual.device() == x.device());
    normalize<false, true><<<x.size(0), threads, 0, stream(x)>>>(
        bf(x), bf(w), nullptr, nullptr, bf(residual), bf(out), width, x.stride(0), out.stride(0), eps);
  } else {
    if (width % 256 == 0 && width <= 8192 && x.stride(0) % 8 == 0 && out.stride(0) % 8 == 0 &&
        aligned8(x) && aligned8(out) && aligned8(w)) {
      auto launch = [&]<int D, int Threads>() {
        rms_striped<D, Threads><<<x.size(0), Threads, 0, stream(x)>>>(
            reinterpret_cast<const Values8*>(bf(x)), reinterpret_cast<const Values8*>(bf(w)),
            reinterpret_cast<Values8*>(bf(out)), x.stride(0) / 8, out.stride(0) / 8, eps);
      };
      switch (width) {
#include "rms.inc"
        default:
          rms_vectors<<<x.size(0), width / 8, 0, stream(x)>>>(
              reinterpret_cast<const Values8*>(bf(x)), reinterpret_cast<const Values8*>(bf(w)),
              reinterpret_cast<Values8*>(bf(out)), width, x.stride(0) / 8, out.stride(0) / 8, eps);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    normalize<false, false><<<x.size(0), threads, 0, stream(x)>>>(
        bf(x), bf(w), nullptr, nullptr, nullptr, bf(out), width, x.stride(0), out.stride(0), eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
