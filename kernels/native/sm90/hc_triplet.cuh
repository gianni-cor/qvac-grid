#pragma once

#include "../common/native_moe_utils.cuh"
#include "async_copy.cuh"

namespace qvac_grid::native_moe {
namespace {
// H100 MHC projection. Each CTA owns 64 residual rows, 24 outputs and
// one K split. Stage the next 64 columns while tensor cores consume the
// current stripe. Each 128-byte row is swizzled at 16-byte granularity.

template<int K>
__device__ __forceinline__ void hc_stage(int4* tile, const int4* x, const int4* high,
                                        const int4* mid, const int4* low, int m, int col) {
  constexpr int pitch = K / 8;
  const int t = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = t / 8 + 16 * i;
    const int src = blockIdx.x * 64 + row;
    hc_copy(tile + row * 8 + ((t & 7) ^ (row & 7)),
            x + (src < m ? src : 0) * pitch + col, src < m);
  }
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int row = t / 8 + 16 * i;
    if (row < 72) {
      auto w = row < 24 ? high : row < 48 ? mid : low;
      hc_copy(tile + (64 + row) * 8 + ((t & 7) ^ (row & 7)),
              w + (row % 24) * pitch + col, true);
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void hc_wgmma(float* a, unsigned long long x, unsigned long long w) {
  asm volatile(
      "{.reg .pred p; setp.ne.b32 p, 1, 0;"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, 0, 0;}"
      : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]),
        "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11])
      : "l"(x), "l"(w) : "memory");
}

template<int K>
__global__ void hc_triplet(const int4* x, const int4* high, const int4* mid, const int4* low,
                           float* dot, float* square, int m) {
  __shared__ __align__(1024) int4 tiles[2][136 * 8];
  const int t = threadIdx.x, l = t & 31, warp = t >> 5;
  const int row0 = blockIdx.x * 64;
  const int steps = (K / 64) / gridDim.y;
  const int begin = blockIdx.y * steps * 8 + (t & 7);
  float acc[3][12] = {}, ss[4] = {};
  hc_stage<K>(tiles[0], x, high, mid, low, m, begin);
  for (int j = 0; j < steps; ++j) {
    int4* tile = tiles[j & 1];
    if (j + 1 < steps) {
      hc_stage<K>(tiles[(j+1) & 1], x, high, mid, low, m, begin + 8 * (j+1));
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    // K-major descriptor, 128-byte swizzle and 1024-byte stride.
    unsigned long long base = (1ULL << 62) | (64ULL << 32) | (1ULL << 16) |
                              (__cvta_generic_to_shared(tile) >> 4);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        hc_wgmma(acc[i], base + k * 2, base + (64 + i * 24) * 8 + k * 2);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int row = t / 8 + 16 * i;
      const auto data = tile[row * 8 + ((t & 7) ^ (row & 7))];
      const auto v = reinterpret_cast<const BF*>(&data);
      float squares[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) squares[k] = float(v[k]) * float(v[k]);
      float s = reduce8(squares);
#pragma unroll
      for (int d = 4; d; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
      ss[i] += s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = row0 + t / 8 + 16 * i;
    if ((t & 7) == 0 && row < m) square[blockIdx.y * m + row] = ss[i];
    const int out = row0 + warp * 16 + l / 4 + 8 * (i / 2);
    if (out < m) {
#pragma unroll
      for (int n = 0; n < 3; ++n) {
        const int idx = 4 * n + i;
        dot[(blockIdx.y * m + out) * 24 + n * 8 + (l % 4) * 2 + i % 2] =
            (acc[0][idx] + acc[1][idx]) + acc[2][idx];
      }
    }
  }
}
}  // namespace

void hc_project(const Tensor& x, const Tensor& hi, const Tensor& mid, const Tensor& lo,
                const Tensor& dot, const Tensor& sq) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &hi, &mid, &lo, &dot, &sq});
  const auto n = x.size(0), splits = sq.size(0);
  TORCH_CHECK(n > 0 && n <= 65536 && x.numel() % (4 * n) == 0);
  const auto hidden = x.numel() / (4 * n);
  TORCH_CHECK(hi.numel() == 24 * 4 * hidden && mid.sizes() == hi.sizes() && lo.sizes() == hi.sizes() &&
              dot.numel() == n * splits * 24 && sq.numel() == n * splits);
  auto vec = [](const Tensor& a) {
    TORCH_CHECK(aligned8(a));
    return reinterpret_cast<const int4*>(bf(a));
  };
  const bool matched = native_shapes::tensor(hidden, [&]<int H>(const auto&, bool supported) {
    TORCH_CHECK(supported, "unsupported native HC split count ", splits);
    hc_triplet<4 * H><<<dim3((n + 63) / 64, splits), 128, 0, stream(x)>>>(
        vec(x), vec(hi), vec(mid), vec(lo), dot.data_ptr<float>(), sq.data_ptr<float>(), n);
  }, splits);
  TORCH_CHECK(matched, "no native HC projection for hidden width ", x.size(-1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
