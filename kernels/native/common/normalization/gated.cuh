#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// Adjacent groups of eight use the same pairwise FP32 reduction as
// the fused RMS gate. Two independent 128-channel rows share a warp.
__global__ void sigmoid_rms128(Values8* x, const Values8* gate, const Values8* gain, I rows, float eps) {
  const I t = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= rows * 16) return;
  const auto a = x[t], z = gate[t], w = gain[t % 16];
  float v[8], g[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    v[i] = float(a.v[i]);
    g[i] = __fdividef(1.f, 1.f + __expf(-float(z.v[i])));
  }
  auto pair = [&](int i) { return fmaf(v[i], v[i], v[i + 1] * v[i + 1]); };
  float ss = (pair(0) + pair(2)) + (pair(4) + pair(6));
  const unsigned mask = __activemask();
#pragma unroll
  for (int k = 8; k; k /= 2) ss += __shfl_xor_sync(mask, ss, k, 16);
  float den;
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(den) : "f"(ss / 128.f + eps));
  const float inv = __fdividef(1.f, den);
  Values8 o;
#pragma unroll
  for (int i = 0; i < 8; i++) o.v[i] = BF(v[i] * inv * float(w.v[i]) * g[i]);
  x[t] = o;
}

// Keep each lane's four values live across the RMS reduction. Issue
// independent gate and gain reads before the shuffle dependency chain.
__global__ void gated128(BF* x, const BF* gate, const BF* gain, I rows, float eps, bool sigmoid) {
  const I row = 4 * I(blockIdx.x) + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x % 32;
  float v[4], z[4], w[4], ss = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = lane + 32 * i;
    v[i] = float(x[row * 128 + j]);
    z[i] = float(gate[row * 128 + j]);
    w[i] = float(gain[j]);
    ss = fmaf(v[i], v[i], ss);
  }
  const float inv = rsqrtf(warp_sum(ss) / 128.f + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float g = (sigmoid ? 1.f : z[i]) / (1.f + __expf(-z[i]));
    x[row * 128 + lane + 32 * i] = BF(v[i] * inv * w[i] * g);
  }
}

__global__ void gated(BF* x, const BF* gate, const BF* gain, int d, float eps, bool sigmoid) {
  I row = blockIdx.x;
  float ss = 0;
  for (int j = threadIdx.x; j < d; j += 32) {
    float a = float(x[row * d + j]);
    ss = fmaf(a, a, ss);
  }
  float inv = rsqrtf(warp_sum(ss) / d + eps);
  for (int j = threadIdx.x; j < d; j += 32) {
    I i = row * d + j;
    float z = float(gate[i]);
    float g = (sigmoid ? 1.f : z) / (1.f + __expf(-z));
    x[i] = BF(float(x[i]) * inv * float(gain[j]) * g);
  }
}
}  // namespace

void gated_norm(const Tensor& x, const Tensor& g, const Tensor& w, float eps, bool sigmoid) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &g, &w});
  TORCH_CHECK(x.numel() == g.numel() && x.size(1) == w.numel());
  if (!x.numel()) return;
  if (sigmoid && x.size(1) == 128 && aligned8(x) && aligned8(g) && aligned8(w)) {
    sigmoid_rms128<<<(x.size(0) + 7) / 8, 128, 0, stream(x)>>>(
        reinterpret_cast<Values8*>(bf(x)), reinterpret_cast<const Values8*>(bf(g)),
        reinterpret_cast<const Values8*>(bf(w)), x.size(0), eps);
  } else if (x.size(1) == 128) {
    gated128<<<(x.size(0) + 3) / 4, 128, 0, stream(x)>>>(bf(x), bf(g), bf(w), x.size(0), eps, sigmoid);
  } else {
    gated<<<x.size(0), 32, 0, stream(x)>>>(bf(x), bf(g), bf(w), x.size(1), eps, sigmoid);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
