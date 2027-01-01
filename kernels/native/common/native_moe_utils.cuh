#pragma once

// CUDA C++ implementations of the SGLang/FlashInfer operators. See NOTICE.
#include "qvac_grid/kernels/native_moe.h"
#include "qvac_grid/kernels/native_sampling.h"
#include "native_shapes.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <mma.h>
#include <ATen/ops/empty.h>
#include <algorithm>

namespace qvac_grid::native_moe {
namespace {
using BF = __nv_bfloat16;
using I = int64_t;
BF* bf(const Tensor& t) {
  return reinterpret_cast<BF*>(t.data_ptr<at::BFloat16>());
}
cudaStream_t stream(const Tensor& t) {
  return c10::cuda::getCurrentCUDAStream(t.get_device()).stream();
}

__device__ float warp_sum(float x) {
#pragma unroll
  for (int d = 1; d < 32; d *= 2) x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
__device__ float row_sum(float x, float* partial) {
  x = warp_sum(x);
  if (blockDim.x == 32) return x;
  if (!(threadIdx.x % 32)) partial[threadIdx.x / 32] = x;
  __syncthreads();
  x = warp_sum(threadIdx.x % 32 < blockDim.x / 32 ? partial[threadIdx.x % 32] : 0.f);
  __syncthreads();
  return x;
}

struct alignas(16) Values8 { BF v[8]; };

bool aligned8(const Tensor& x) {
  return (reinterpret_cast<std::uintptr_t>(x.data_ptr()) & 15) == 0;
}

// Match the pairwise register tree followed by descending lane shuffles.
// Each stripe covers 1024 elements.
__device__ __forceinline__ float reduce8(const float (&v)[8]) {
  return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}
template<int Stripes>
__device__ __forceinline__ float reduce_stripes(const float (&v)[Stripes], float* buf) {
  static_assert(Stripes >= 4 && Stripes <= 8);
  float s = (v[0] + v[1]) + (v[2] + v[3]);
  if constexpr (Stripes > 4) s += v[4];
  if constexpr (Stripes > 5) s += v[5];
  if constexpr (Stripes > 6) s += v[6];
  if constexpr (Stripes > 7) s += v[7];
#pragma unroll
  for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
  if (!(threadIdx.x & 31)) buf[threadIdx.x / 32] = s;
  __syncthreads();
  s = buf[threadIdx.x & 3];
  s += __shfl_xor_sync(0xffffffff, s, 2);
  return s + __shfl_xor_sync(0xffffffff, s, 1);
}
__device__ __forceinline__ float approx_sqrt(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

void same_device(const Tensor& x, std::initializer_list<const Tensor*> tensors) {
  for (auto t : tensors) TORCH_CHECK(t->is_contiguous() && t->device() == x.device());
}

struct Indices {
  const void* p;
  bool wide;
  Indices() : p(nullptr), wide(false) {}
  explicit Indices(const Tensor& t) : p(t.data_ptr()), wide(t.scalar_type() == at::kLong) {
    TORCH_CHECK(wide || t.scalar_type() == at::kInt);
  }
  __device__ I operator[](I i) const {
    return wide ? static_cast<const I*>(p)[i] : static_cast<const int*>(p)[i];
  }
};
using F8 = __nv_fp8_e4m3;
F8* fp8(const Tensor& x) {
  return reinterpret_cast<F8*>(x.data_ptr<at::Float8_e4m3fn>());
}
}  // namespace
}  // namespace qvac_grid::native_moe
