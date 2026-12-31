#include "native_shapes.h"
// CUDA C++ implementation of the FlashInfer SM90 context-parallel GDN
// recurrences. See third_party/flashinfer-gdn/README.md for provenance.
#include "qvac_grid/kernels/native_context.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <stdexcept>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include "flashinfer/flat/ampere/collective/flat_collective_inverse.hpp"

namespace qvac_grid::native_cuda {
namespace {
using BF = __nv_bfloat16;
using Half = cutlass::half_t;
constexpr int D = native_shapes::gdn_head_dim;
constexpr int Tile = 64;
constexpr int State = D * D;

// One warp holds 16 rows, with each lane owning two adjacent columns
// in each half of a 16-by-8 MMA fragment.
struct Acc {
  float a, b, c, d;
};
__device__ unsigned pair(float x, float y) {
  auto v = __floats2bfloat162_rn(x, y);
  return unsigned(__bfloat16_as_ushort(v.x)) | (unsigned(__bfloat16_as_ushort(v.y)) << 16);
}
__device__ unsigned read_pair(const BF* x) {
  return *reinterpret_cast<const unsigned*>(x);
}
__device__ void mma(Acc& z, unsigned a, unsigned b, unsigned c, unsigned d,
                    unsigned x, unsigned y) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(z.a), "+f"(z.b), "+f"(z.c), "+f"(z.d)
      : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}
__device__ void update(Acc& z, Acc lo, Acc hi, const BF* rhs) {
  mma(z, pair(lo.a, lo.b), pair(lo.c, lo.d), pair(hi.a, hi.b), pair(hi.c, hi.d),
      read_pair(rhs), read_pair(rhs + 8));
}
__device__ void scale(Acc& v, float g) {
  v.a *= g; v.b *= g; v.c *= g; v.d *= g;
}
__device__ void store(float* p, Acc x) {
  p[0] = x.a; p[1] = x.b;
  p[8 * D] = x.c; p[8 * D + 1] = x.d;
}
// The last chunk of each sequence does not need a transfer. All other
// chunks contain full 64-token tiles.
__device__ bool last(const ContextChunks& p, int chunk) {
  for (int i = 1; i <= p.batch; ++i)
    if (chunk + 1 == p.sequences[i]) return true;
  return false;
}

// Compute X = -diag(beta) (I + tril(diag(beta) K K^T, -1))^-T K.
// The shared inverse uses the same FP16 blockwise solve as the prefill.
__global__ void transform_keys(ContextChunks p) {
  using namespace cute;
  int chunk = blockIdx.z, head = blockIdx.y, tile = blockIdx.x;
  if (last(p, chunk)) return;
  int start = p.offsets[chunk] + tile * Tile;
  auto k = static_cast<const BF*>(p.key) + (start * p.heads + head / (p.values / p.heads)) * D;
  int stride = p.heads * D;
  int group = threadIdx.x % 32 / 4, col = 2 * (threadIdx.x % 4);
  int row = threadIdx.x / 32 * 16 + group;
  __shared__ __align__(128) Half storage[Tile * Tile];
  auto layout = tile_to_shape(GMMA::Layout_K_INTER_Atom<Half>{},
                              Shape<_64, _64>{}, Step<_1, _2>{});
  auto inv = make_tensor(make_smem_ptr(storage), layout);
  float b0 = p.beta[(start + row) * p.values + head];
  float b1 = p.beta[(start + row + 8) * p.values + head];
  Acc prod[8]{};
  #pragma unroll
  for (int i = 0; i < D; i += 16) {
    auto x = k + row * stride + i + col;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto y = k + (8 * j + group) * stride + i + col;
      mma(prod[j], read_pair(x), read_pair(x + 8 * stride), read_pair(x + 8),
          read_pair(x + 8 * stride + 8), read_pair(y), read_pair(y + 8));
    }
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int t = j * 8 + col;
    inv(row, t) = Half(row > t ? prod[j].a * b0 : 0.f);
    inv(row, t + 1) = Half(row > t + 1 ? prod[j].b * b0 : 0.f);
    inv(row + 8, t) = Half(row + 8 > t ? prod[j].c * b1 : 0.f);
    inv(row + 8, t + 1) = Half(row + 8 > t + 1 ? prod[j].d * b1 : 0.f);
  }
  __syncthreads();
  flat::collective::CollectiveInverse<Half, true, false>(1).compute(inv);
  __syncthreads();
  Acc result[16]{};
  #pragma unroll
  for (int t = 0; t < Tile; t += 16) {
    auto elem = [&](int r, int c, float b) {
      return pair(-b * float(inv(c, r)), -b * float(inv(c + 1, r)));
    };
    unsigned a = elem(row, t + col, b0), b = elem(row + 8, t + col, b1);
    unsigned c = elem(row, t + col + 8, b0), d = elem(row + 8, t + col + 8, b1);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      auto y = k + (t + col) * stride + group + j * 8;
      mma(result[j], a, b, c, d, pair(float(y[0]), float(y[stride])),
          pair(float(y[8 * stride]), float(y[9 * stride])));
    }
  }
  auto out = static_cast<BF*>(p.transformed) +
      ((std::int64_t(chunk) * p.values + head) * p.length + tile * Tile) * D;
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    auto dst = out + (8 * j + col) * Tile + row;
    dst[0] = BF(result[j].a); dst[Tile] = BF(result[j].b);
    dst[8] = BF(result[j].c); dst[Tile + 8] = BF(result[j].d);
  }
}

// Prefix products are evaluated in log space with a scan over two warps'
// worth of positions, matching the order in the prefill main loop.
__device__ void coefficients(const float* alpha, int stride, float* coef) {
  int lane = threadIdx.x % 32;
  float x = __log2f(alpha[lane * stride] + 1.e-10f);
  float y = __log2f(alpha[(lane + 32) * stride] + 1.e-10f);
  #pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    float a = __shfl_up_sync(0xffffffff, x, d), b = __shfl_up_sync(0xffffffff, y, d);
    if (lane >= d) { x += a; y += b; }
  }
  y += __shfl_sync(0xffffffff, x, 31);
  float end = __shfl_sync(0xffffffff, y, 31);
  coef[lane] = -exp2f(end - x);
  coef[lane + 32] = -exp2f(end - y);
  if (!lane) coef[64] = exp2f(end);
}

// A chunk maps its initial state S to S M + N. M and N are independent
// here, so different warps evaluate rows of both matrices concurrently.
__global__ void chunk_affine(ContextChunks p) {
  int chunk = blockIdx.z, h = blockIdx.y;
  if (last(p, chunk)) return;
  bool transfer = blockIdx.x < 2;
  int group = threadIdx.x % 32 / 4, col = 2 * (threadIdx.x % 4);
  int row = blockIdx.x % 2 * 64 + threadIdx.x / 32 * 16 + group;
  int ks = p.heads * D, vs = p.values * D;
  auto idx = std::int64_t(chunk) * p.values + h;
  auto start = p.offsets[chunk];
  auto k = static_cast<const BF*>(p.key) + start * ks + h / (p.values / p.heads) * D;
  auto v = static_cast<const BF*>(p.value) + start * vs + h * D;
  auto x = static_cast<const BF*>(p.transformed) + idx * p.length * D;
  Acc state[16]{};
  if (transfer) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      int t = 8 * j + col;
      state[j] = {float(t == row), float(t + 1 == row),
                  float(t == row + 8), float(t + 1 == row + 8)};
    }
  }
  // Stage each panel once for the four warps in this block. Padding by
  // one vector keeps the strided MMA operands in distinct shared banks.
  constexpr int KPitch = D + 8, XPitch = Tile + 8;
  __shared__ __align__(16) BF panels[Tile * KPitch + (D + Tile) * XPitch];
  BF* keys = panels;
  BF* transformed = keys + Tile * KPitch;
  BF* vals = transformed + D * XPitch;
  __shared__ float coeff[65];
  int lane = threadIdx.x % 16;
  int first = threadIdx.x / 16;
  auto load_keys = [&](int t) {
    #pragma unroll
    for (int i = first; i < Tile; i += 8)
      __pipeline_memcpy_async(keys + i * KPitch + 8 * lane, k + (t + i) * ks + 8 * lane, 16);
    if (!transfer) {
      #pragma unroll
      for (int i = threadIdx.x / 8; i < Tile; i += 16) {
        int base = (threadIdx.x % 8) * 8;
        __pipeline_memcpy_async(vals + i * XPitch + base,
            v + (t + i) * vs + blockIdx.x % 2 * 64 + base, 16);
      }
    }
    __pipeline_commit();
  };
  load_keys(0);
  for (int t = 0; t < p.length; t += Tile) {
    #pragma unroll
    for (int i = threadIdx.x / 8; i < D; i += 16) {
      int base = (threadIdx.x % 8) * 8;
      __pipeline_memcpy_async(transformed + i * XPitch + base, x + t * D + i * Tile + base, 16);
    }
    __pipeline_commit();
    if (threadIdx.x < 32) coefficients(p.alpha + (start + t) * p.values + h, p.values, coeff);
    __pipeline_wait_prior(1);
    __syncthreads();
    Acc z[8]{};
    #pragma unroll
    for (int i = 0; i < D; i += 16) {
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        update(z[j], state[i / 8], state[i / 8 + 1], keys + (8 * j + group) * KPitch + i + col);
    }
    __syncthreads();
    float end = coeff[64];
    if (!transfer) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int u = 8 * j + col;
        auto y = vals + u * XPitch + row % 64;
        z[j].a = fmaf(end, z[j].a, float(y[0]) * coeff[u]);
        z[j].b = fmaf(end, z[j].b, float(y[XPitch]) * coeff[u + 1]);
        z[j].c = fmaf(end, z[j].c, float(y[8]) * coeff[u]);
        z[j].d = fmaf(end, z[j].d, float(y[XPitch + 8]) * coeff[u + 1]);
      }
    }
    __pipeline_wait_prior(0);
    __syncthreads();
    if (t + Tile < p.length) load_keys(t + Tile);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (!transfer) scale(state[j], end);
      #pragma unroll
      for (int i = 0; i < Tile; i += 16)
        update(state[j], z[i / 8], z[i / 8 + 1], transformed + (j * 8 + group) * XPitch + i + col);
      if (transfer) scale(state[j], end);
    }
    __syncthreads();
  }
  auto out = (transfer ? p.transfer : p.local) + idx * State;
  #pragma unroll
  for (int j = 0; j < 16; ++j) store(out + row * D + j * 8 + col, state[j]);
}

// Compose the affine maps in sequence order. The HMMA path consumes the
// high TF32 bits of each FP32 register with a paired K permutation.
__global__ void fixup(ContextChunks p) {
  int h = blockIdx.y, b = blockIdx.z;
  int group = threadIdx.x % 32 / 4, col = 2 * (threadIdx.x % 4);
  int row = blockIdx.x * 16 + group;
  auto in = p.initial + (b * p.values + h) * State;
  Acc s[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    auto ptr = in + row * D + j * 8 + col;
    s[j] = {ptr[0], ptr[1], ptr[8 * D], ptr[8 * D + 1]};
  }
  for (int c = p.sequences[b]; c < p.sequences[b + 1]; ++c) {
    auto pos = (std::int64_t(c) * p.values + h) * State;
    #pragma unroll
    for (int j = 0; j < 16; ++j) store(p.fixed + pos + row * D + j * 8 + col, s[j]);
    if (c + 1 == p.sequences[b + 1]) break;
    Acc next[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      auto n = p.local + pos + row * D + j * 8 + col;
      Acc v{n[0], n[1], n[8 * D], n[8 * D + 1]};
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        auto m = p.transfer + pos + (8 * i + col) * D + 8 * j + group;
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(v.a), "+f"(v.b), "+f"(v.c), "+f"(v.d)
            : "r"(__float_as_uint(s[i].a)), "r"(__float_as_uint(s[i].c)),
              "r"(__float_as_uint(s[i].b)), "r"(__float_as_uint(s[i].d)),
              "r"(__float_as_uint(m[0])), "r"(__float_as_uint(m[D])));
      }
      next[j] = v;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) s[j] = next[j];
  }
}
}  // namespace

void prepare_context(cudaStream_t stream, const ContextChunks& p) {
  transform_keys<<<dim3(p.length / Tile, p.values, p.chunks), 128, 0, stream>>>(p);
  chunk_affine<<<dim3(4, p.values, p.chunks), 128, 0, stream>>>(p);
  fixup<<<dim3(8, p.values, p.batch), 32, 0, stream>>>(p);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}  // namespace qvac_grid::native_cuda
