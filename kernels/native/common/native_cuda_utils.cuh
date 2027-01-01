#pragma once

#include "native_shapes.h"
// CUDA C++ ports of the corresponding SGLang operators. See NOTICE.
#include "qvac_grid/kernels/native_cuda.h"
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace qvac_grid::native_cuda {

namespace {
using BF = __nv_bfloat16;
using I = std::int64_t;
static_assert(sizeof(BF) == sizeof(at::BFloat16));

BF* bf(const Tensor& x) {
  return reinterpret_cast<BF*>(x.data_ptr<at::BFloat16>());
}
cudaStream_t stream(const Tensor& x) {
  return c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
}
void check() {
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
int tiles(I n, int width) { return static_cast<int>((n + width - 1) / width); }
// Match the approximate sqrt and full-range division used by the
// reference kernels. One ULP here can change BF16 rounding downstream.
__device__ float root(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ float sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

// A physical request row may be addressed by either int32 or int64.
struct Index {
  const void* ptr;
  bool wide;
  explicit Index(const Tensor& t) : ptr(t.data_ptr()), wide(t.scalar_type() == at::kLong) {
    if (!wide && t.scalar_type() != at::kInt) throw std::invalid_argument("expected int32 or int64 indices");
  }
  __device__ I operator[](I i) const {
    return wide ? static_cast<const I*>(ptr)[i] : static_cast<const int*>(ptr)[i];
  }
};

__device__ float warp_sum(float x) {
  #pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
template<int Threads>
__device__ float sum(float x) {
  __shared__ float partial[Threads / 32];
  float r = warp_sum(x);
  if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = r;
  __syncthreads();
  int lane = threadIdx.x & 31;
  return warp_sum(lane < Threads / 32 ? partial[lane] : 0.f);
}

template<int Width>
struct alignas(Width * sizeof(BF)) Pack {
  BF x[Width];
};

template<int Width>
__device__ float row_energy(const float (&x)[Width]) {
  float sq[Width];
  #pragma unroll
  for (int j = 0; j < Width; ++j) sq[j] = __fmul_rn(x[j], x[j]);
  float ss = (sq[0] + sq[1]) + (sq[2] + sq[3]);
  if constexpr (Width == 8) ss += (sq[4] + sq[5]) + (sq[6] + sq[7]);
  #pragma unroll
  for (int d = 64 / Width; d; d >>= 1) ss += __shfl_xor_sync(__activemask(), ss, d);
  return ss;
}
}  // namespace
}  // namespace qvac_grid::native_cuda
