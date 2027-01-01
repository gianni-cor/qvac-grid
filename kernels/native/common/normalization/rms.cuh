#pragma once

#include "../native_cuda_utils.cuh"

namespace qvac_grid::native_cuda {
namespace {
// Keep each lane's sequence of 128-bit groups and the increasing-distance
// butterfly identical to the Gemma reference. Accumulate x + residual in
// FP32 before rounding the value written back to the residual stream.
template<int Groups>
__global__ void rms(const BF* x, BF* y, BF* residual, const BF* weight, int cols, float eps) {
  constexpr int threads = 64;
  I row = I(blockIdx.x) * cols;
  float ss = 0.f;
  using Vec = Pack<8>;
  float sums[Groups][8];
  #pragma unroll
  for (int tile = 0; tile < Groups; ++tile) {
    int col = 8 * (threadIdx.x + tile * threads);
    if (col >= cols) break;
    Vec a = *reinterpret_cast<const Vec*>(x + row + col);
    Vec r;
    if (residual) r = *reinterpret_cast<const Vec*>(residual + row + col);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = float(a.x[j]);
      if (residual) {
        v += float(r.x[j]);
        r.x[j] = BF(v);
      }
      sums[tile][j] = v;
      ss = fmaf(v, v, ss);
    }
    if (residual) *reinterpret_cast<Vec*>(residual + row + col) = r;
  }
  #pragma unroll
  for (int d = 1; d < 32; d *= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
  __shared__ float partial[2];
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = ss;
  __syncthreads();
  float inv = rsqrtf(__fdiv_rn(partial[0] + partial[1], float(cols)) + eps);
  #pragma unroll
  for (int tile = 0; tile < Groups; ++tile) {
    int col = 8 * (threadIdx.x + tile * threads);
    if (col >= cols) break;
    Vec w = *reinterpret_cast<const Vec*>(weight + col);
    Vec result;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      result.x[j] = BF(sums[tile][j] * inv * (float(w.x[j]) + 1.f));
    *reinterpret_cast<Vec*>(y + row + col) = result;
  }
}

template<int Width>
__global__ void gated_rms(const BF* x, BF* y, const BF* weight, const BF* z,
                          float* rstd, int heads, I sx, I sy, I st, I sh, float eps, int n) {
  constexpr int lanes = 128 / Width;
  int row = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
  if (row >= n) return;
  int i = (threadIdx.x % lanes) * Width;
  using Vec = Pack<Width>;
  Vec input = *reinterpret_cast<const Vec*>(x + row * sx + i);
  Vec gate = *reinterpret_cast<const Vec*>(z + (row / heads) * st + (row % heads) * sh + i);
  Vec weights = *reinterpret_cast<const Vec*>(weight + i);
  float v[Width];
  #pragma unroll
  for (int j = 0; j < Width; ++j) v[j] = float(input.x[j]);
  float inv = rsqrtf(row_energy(v) * (1.f / 128) + eps);
  if (!i) rstd[row] = inv;
  Vec result;
  #pragma unroll
  for (int j = 0; j < Width; ++j) {
    float g = float(gate.x[j]);
    result.x[j] = BF(v[j] * inv * float(weights.x[j]) * (g * sigmoid(g)));
  }
  *reinterpret_cast<Vec*>(y + row * sy + i) = result;
}
}  // namespace

void gated_norm(const Tensor& x, const Tensor& out, const Tensor& weight,
                const Tensor& z, const Tensor& rstd, float eps, int rows) {
  auto launch = [&]<int Width>() {
    gated_rms<Width><<<tiles(x.size(0), Width), 128, 0, stream(x)>>>(
      bf(x), bf(out), bf(weight), bf(z), rstd.data_ptr<float>(),
      z.dim() == 3 ? z.size(1) : 1, x.stride(0), out.stride(0), z.stride(0),
      z.dim() == 3 ? z.stride(1) : 0, eps, x.size(0));
  };
  if (rows == 4) launch.template operator()<8>();
  else launch.template operator()<4>();
  check();
}

void shifted_rms_norm(const Tensor& x, const Tensor& weight, const Tensor& out, float eps,
           const Tensor* residual) {
  if (!x.numel()) return;
  TORCH_CHECK(native_shapes::shifted_rms(x.size(1)) &&
              x.size(1) == weight.numel() && x.is_contiguous() && weight.is_contiguous() &&
              (reinterpret_cast<std::uintptr_t>(x.data_ptr()) |
               reinterpret_cast<std::uintptr_t>(weight.data_ptr()) |
               reinterpret_cast<std::uintptr_t>(out.data_ptr()) |
               (residual ? reinterpret_cast<std::uintptr_t>(residual->data_ptr()) : 0)) % 16 == 0);
  rms<12><<<x.size(0), 64, 0, stream(x)>>>(bf(x), bf(out), residual ? bf(*residual) : nullptr,
                                        bf(weight), x.size(1), eps);
  check();
}
}  // namespace qvac_grid::native_cuda
