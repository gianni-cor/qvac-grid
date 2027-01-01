#pragma once

#include "../common/native_cuda_utils.cuh"

namespace qvac_grid::native_cuda {
namespace {
// Each CTA has a distinct slot on every peer. Release publishes the multicast
// stores before any rank starts consuming the gathered logits.
__device__ void barrier(unsigned** pads, int rank, int world) {
  int peer = threadIdx.x;
  if (peer < world) {
    int base = blockIdx.x * world;
    unsigned* send = pads[peer] + base + rank;
    unsigned* wait = pads[rank] + base + peer;
    unsigned old;
    do {
      asm volatile("atom.global.sys.release.cas.b32 %0, [%1], 0, 1;" : "=r"(old) : "l"(send) : "memory");
    } while (old != 0);
    do {
      asm volatile("atom.global.sys.acquire.cas.b32 %0, [%1], 1, 0;" : "=r"(old) : "l"(wait) : "memory");
    } while (old != 1);
  }
  __syncthreads();
}
// Compact attention DP has a single owner per row. Write that row directly
// to every expert rank instead of reducing a zero-filled tensor. Recompute
// offsets from device counts so a replay can change all participating ranks.
__global__ void gather_packed_kernel(const uint4* x, const I* counts, uint4* dest, unsigned** pads,
                                     int rank, int world, I width, I slot, I rows) {
#if __CUDA_ARCH__ >= 900
  I start = 0;
  for (int p = 0; p < rank; ++p) start += counts[p];
  const I count = counts[rank];
  barrier(pads, rank, world);
  if (start >= 0 && start < rows) {
    const I live = min(min(count, slot), rows - start) * width;
    // The final rank owns any unused tail of the packed output.
    const I end = rank == world - 1 ? (rows - start) * width : live;
    for (I j = blockIdx.x * blockDim.x + threadIdx.x; j < end; j += gridDim.x * blockDim.x) {
      const uint4 v = j < live ? x[j] : uint4{};
      asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::
                   "l"(dest + start * width + j), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
  }
  __syncthreads();
  barrier(pads, rank, world);
#else
  asm volatile("trap;");
#endif
}
__global__ void gather_kernel(const uint4* x, uint4* dest, unsigned** pads,
                              int rank, int world, I width, I stride, I count, bool skip) {
#if __CUDA_ARCH__ >= 900
  if (!skip) barrier(pads, rank, world);
  for (I i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    uint4 v = x[i];
    uint4* dst = dest + (i / width) * stride + rank * width + i % width;
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::
                 "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
  __syncthreads();
  barrier(pads, rank, world);
#else
  asm volatile("trap;");
#endif
}
}  // namespace

void gather(const Tensor& x, void* multicast, void* signals, int rank, int world,
            long width, int blocks, bool skip_entry) {
  gather_kernel<<<blocks, 1024, 0, stream(x)>>>(static_cast<const uint4*>(x.data_ptr()),
      static_cast<uint4*>(multicast), static_cast<unsigned**>(signals), rank, world,
      x.size(1) / 8, width / 8, x.numel() / 8, skip_entry);
  check();
}
void gather_packed(const Tensor& x, const Tensor& counts, void* multicast, void* signals,
                   int rank, int world, long rows, int blocks) {
  gather_packed_kernel<<<blocks, 256, 0, stream(x)>>>(static_cast<const uint4*>(x.data_ptr()),
      counts.data_ptr<I>(), static_cast<uint4*>(multicast), static_cast<unsigned**>(signals),
      rank, world, x.size(1) / 8, x.size(0), rows);
  check();
}
}  // namespace qvac_grid::native_cuda
