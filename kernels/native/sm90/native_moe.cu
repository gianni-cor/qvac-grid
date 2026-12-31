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

// Packed maps hold physical rows. Indexed maps hold expert IDs and the
// physical row is the slot itself. Invalid routes must never read down.
template <bool Packed, bool Shared>
__global__ void weighted_rows(const BF* down, const int* routes, const float* weights, BF* out,
                              const BF* shared, float scale, int width, int k, I rows) {
  const I t = blockIdx.x;
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j >= width) return;
  float acc = 0;
  for (I slot = t * k; slot < (t + 1) * k; ++slot) {
    const int route = routes[slot];
    if (route < 0) continue;
    const I src = Packed ? route : slot;
    if (src >= rows) continue;
    const float w = Packed ? weights[slot] : weights[slot] * scale;
    acc = fmaf(float(down[src * width + j]), w, acc);
  }
  const I idx = t * width + j;
  BF rounded = BF(Packed ? acc * scale : acc);
  if constexpr (Shared) rounded = BF(float(rounded) + float(shared[idx]));
  out[idx] = rounded;
}

// Keep all 16-byte pieces of a routed row close in launch order. This
// matters when sampling six unrelated rows from a large packed tensor.
struct alignas(16) Values8 { BF v[8]; };
template <bool Packed, bool Shared, int K>
__global__ void weighted_vectors(const Values8* down, const int* routes, const float* weights,
                                 Values8* out, const Values8* shared, float scale, int stride, I rows) {
  const int tiles = (stride + 127) / 128;
  const I t = blockIdx.x / tiles;
  const int j = (blockIdx.x % tiles) * 128 + threadIdx.x;
  if (j >= stride) return;
  float acc[8] = {};
#pragma unroll
  for (int i = 0; i < K; ++i) {
    const I slot = t * K + i;
    const int route = routes[slot];
    const I src = Packed ? route : slot;
    if (route < 0 || src >= rows) continue;
    const auto v = down[src * stride + j];
    const float gain = Packed ? weights[slot] : weights[slot] * scale;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(float(v.v[e]), gain, acc[e]);
  }
  const I idx = t * stride + j;
  Values8 result, side;
  if constexpr (Shared) side = shared[idx];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    BF value = BF(Packed ? acc[i] * scale : acc[i]);
    if constexpr (Shared) value = BF(float(value) + float(side.v[i]));
    result.v[i] = value;
  }
  out[idx] = result;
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

bool aligned8(const Tensor& x) {
  return (reinterpret_cast<std::uintptr_t>(x.data_ptr()) & 15) == 0;
}

template <class T>
__global__ void quant_groups(const T* in, __nv_fp8_e4m3* out, float* scales, int group, I n, bool round) {
  const I row = I(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= n) return;
  const int lane = threadIdx.x % 32;
  float amax = 1.e-4f;
  for (int i = lane; i < group; i += 32) amax = fmaxf(amax, fabsf(float(in[row * group + i])));
#pragma unroll
  for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
  float s = amax * (1.f / 448.f);
  if (round) s = exp2f(ceilf(log2f(s)));
  if (!lane) scales[row] = s;
  for (int i = lane; i < group; i += 32) {
    const I j = row * group + i;
    out[j] = __nv_fp8_e4m3(__fdiv_rn(float(in[j]), s));
  }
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

void reduce_experts(const Tensor& down, const Tensor& routes, const Tensor& weights, const Tensor& out,
                    float scale, bool packed, const Tensor& shared) {
  const c10::cuda::CUDAGuard guard(out.device());
  TORCH_CHECK(out.dim() == 2 && routes.dim() == 2 && weights.sizes() == routes.sizes() &&
              routes.size(0) == out.size(0) && down.size(-1) == out.size(1) &&
              (packed || down.numel() == routes.numel() * out.size(1)));
  for (auto t : {&down, &routes, &weights, &out})
    TORCH_CHECK(t->is_contiguous() && t->device() == out.device());
  if (!out.numel()) return;
  const dim3 grid(out.size(0), (out.size(1) + 255) / 256);
  auto launch = [&]<bool P, bool S>() {
    if ((routes.size(1) == 6 || (P && routes.size(1) == 8)) &&
        out.size(1) % 8 == 0 && aligned8(down) && aligned8(out) &&
        (!S || aligned8(shared))) {
      const auto stride = out.size(1) / 8;
      auto reduce = routes.size(1) == 6 ? weighted_vectors<P, S, 6> : weighted_vectors<P, S, 8>;
      reduce<<<out.size(0) * ((stride + 127) / 128), 128, 0, stream(out)>>>(
          reinterpret_cast<const Values8*>(bf(down)), routes.data_ptr<int>(), weights.data_ptr<float>(),
          reinterpret_cast<Values8*>(bf(out)), S ? reinterpret_cast<const Values8*>(bf(shared)) : nullptr,
          scale, stride, down.numel() / out.size(1));
      return;
    }
    weighted_rows<P, S><<<grid, 256, 0, stream(out)>>>(
        bf(down), routes.data_ptr<int>(), weights.data_ptr<float>(), bf(out), S ? bf(shared) : nullptr, scale,
        out.size(1), routes.size(1), down.numel() / out.size(1));
  };
  if (shared.defined()) {
    TORCH_CHECK(packed && shared.sizes() == out.sizes() && shared.device() == out.device() &&
                shared.is_contiguous());
    launch.operator()<true, true>();
  } else if (packed)
    launch.operator()<true, false>();
  else
    launch.operator()<false, false>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize(const Tensor& x, const Tensor& out, const Tensor& scales, int group, bool round) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(group > 0 && x.numel() == scales.numel() * group && out.numel() == x.numel() &&
              x.is_contiguous() && scales.is_contiguous() && out.is_contiguous() &&
              scales.device() == x.device() && out.device() == x.device());
  if (!x.numel()) return;
  auto dst = reinterpret_cast<__nv_fp8_e4m3*>(out.data_ptr<at::Float8_e4m3fn>());
  auto launch = [&](auto src) {
    quant_groups<<<(scales.numel() + 7) / 8, 256, 0, stream(x)>>>(src, dst, scales.data_ptr<float>(), group,
                                                                  scales.numel(), round);
  };
  if (x.scalar_type() == at::kFloat)
    launch(x.data_ptr<float>());
  else if (x.scalar_type() == at::kHalf)
    launch(reinterpret_cast<__half*>(x.data_ptr<at::Half>()));
  else
    launch(bf(x));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__global__ void post_vectors(const Values8* x, const Values8* r, const float* post,
                             const float* combine, Values8* out, int stride) {
  const int tiles = (stride + 127) / 128;
  const I t = blockIdx.x / tiles;
  const int j = (blockIdx.x % tiles) * 128 + threadIdx.x;
  if (j >= stride) return;
  const auto branch = x[t * stride + j];
  Values8 residual[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) residual[c] = r[(t * 4 + c) * stride + j];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    Values8 value;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      // The TileLang post kernel rounds the first residual product
      // before contracting the branch term. BF16 ties depend on it.
      float sum = fmaf(post[t * 4 + k], float(branch.v[i]),
                       __fmul_rn(combine[t * 16 + k], float(residual[0].v[i])));
#pragma unroll
      for (int c = 1; c < 4; ++c)
        sum = fmaf(combine[t * 16 + c * 4 + k], float(residual[c].v[i]), sum);
      value.v[i] = BF(sum);
    }
    out[(t * 4 + k) * stride + j] = value;
  }
}
__global__ void post4(const BF* x, const BF* r, const float* p, const float* c, BF* out, int h) {
  const I t = blockIdx.x;
  int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= h) return;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = float(r[(t * 4 + j) * h + i]);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float a = fmaf(p[t * 4 + k], float(x[t * h + i]), __fmul_rn(c[t * 16 + k], v[0]));
#pragma unroll
    for (int j = 1; j < 4; ++j) a = fmaf(c[t * 16 + j * 4 + k], v[j], a);
    out[(t * 4 + k) * h + i] = BF(a);
  }
}

// The Hopper decode policy uses independent 256-column K splits.
// BF16 residuals have no TF32 remainder. Each 64-column product starts
// with the increment from the low bits of the FP32 mixing weights.
__device__ __forceinline__ void hc_tf(float* d, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int K, bool Aligned>
__global__ void hc_small(const BF* x, const float* w, float* dot, float* square, int m) {
  int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  int row = blockIdx.x * 16;
  int start = blockIdx.y * 256;
  // Each block owns eight outputs. Spread the four independent 64-column
  // MMA tiles across warps, then add their results in the original order.
  const int group = blockIdx.z;
  if (warp >= 4) {
    for (int i = row + group + 3 * (warp - 4); i < min(m, row + 16); i += 3 * (blockDim.x / 32 - 4)) {
      float sum = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const auto* v = x + i * K + start + b * 64;
        float a = float(v[lane]), c = float(v[32 + lane]);
        float s = a * a, t = c * c;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
          s += __shfl_xor_sync(0xffffffff, s, d);
          t += __shfl_xor_sync(0xffffffff, t, d);
        }
        sum += s + t;
      }
      if (!lane) square[blockIdx.y * m + i] = sum;
    }
    return;
  }
  __shared__ float tiles[4][4][32];
  const int b = warp;
  unsigned a[8][4], hi[8][2], lo[8][2];
  float sum[4] = {};
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      // Load even and odd columns together, then feed the original MMA
      // instruction sequence. Views with odd offsets use scalar loads.
      int col = start + b * 64 + pair * 16 + j * 8 + (lane % 4) * 2;
      const float* wp = w + (group * 8 + lane / 4) * K + col;
      float2 values;
      if constexpr (Aligned) values = *reinterpret_cast<const float2*>(wp);
      else values = make_float2(wp[0], wp[1]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = 2 * pair + k;
        const float v = k ? values.y : values.x;
        hi[i][j] = (__float_as_uint(v) + 4096u) & ~8191u;
        lo[i][j] = __float_as_uint(v - __uint_as_float(hi[i][j])) & ~8191u;
      }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r = row + p * 8 + lane / 4;
        unsigned bits = 0;
        if (r < m) {
          const BF* xp = x + r * K + col;
          if constexpr (Aligned) bits = *reinterpret_cast<const unsigned*>(xp);
          else bits = __bfloat16_as_ushort(xp[0]) | (unsigned(__bfloat16_as_ushort(xp[1])) << 16);
        }
        a[2 * pair][2 * j + p] = bits << 16;
        a[2 * pair + 1][2 * j + p] = bits & 0xffff0000u;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) hc_tf(sum, a[i], lo[i]);
#pragma unroll
  for (int i = 0; i < 8; ++i) hc_tf(sum, a[i], hi[i]);
#pragma unroll
  for (int i = 0; i < 4; ++i) tiles[b][i][lane] = sum[i];
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float total = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) total += tiles[k][i][lane];
    int r = row + lane / 4 + (i / 2) * 8;
    if (r < m) dot[(blockIdx.y * m + r) * 24 + group * 8 + (lane % 4) * 2 + i % 2] = total;
  }
}

// At a fused residual boundary the split is along the hidden axis
// inside every stream. Preserve the BF16 intermediate and accumulate
// streams in order, then reduce each warp and finally the eight warps.
template <int H, int Splits, int Columns>
__global__ void post_project(const BF* x, const BF* r, const float* p, const float* c,
                             const float* fn, BF* out, float* dot, float* square) {
  constexpr int span = H / Splits;
  const int row = blockIdx.x, first = blockIdx.y * span, col = blockIdx.z * Columns;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  float acc[Columns + 1] = {};
  __shared__ float partial[8][Columns + 1];
#pragma unroll
  for (int j = 0; j < span; j += 256) {
    const int d = first + j + t;
    float h = float(x[row * H + d]), v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = float(r[(row * 4 + k) * H + d]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float a = fmaf(p[row * 4 + k], h, __fmul_rn(c[row * 16 + k], v[0]));
#pragma unroll
      for (int i = 1; i < 4; ++i) a = fmaf(c[row * 16 + 4 * i + k], v[i], a);
      BF y = BF(a);
      if (!col) {
        out[(row * 4 + k) * H + d] = y;
        acc[Columns] = fmaf(float(y), float(y), acc[Columns]);
      }
#pragma unroll
      for (int i = 0; i < Columns; ++i)
        acc[i] = fmaf(fn[((col + i) * 4 + k) * H + d], float(y), acc[i]);
    }
  }
#pragma unroll
  for (int i = 0; i <= Columns; ++i) {
    float a = acc[i];
#pragma unroll
    for (int s = 16; s; s >>= 1) a += __shfl_xor_sync(0xffffffff, a, s);
    if (!lane) partial[warp][i] = a;
  }
  __syncthreads();
  if (t <= Columns) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a += partial[i][t];
    const int part = blockIdx.y * gridDim.x + row;
    if (t < Columns) dot[part * 24 + col + t] = a;
    else if (!col) square[part] = a;
  }
}

// A pair of warps computes two projection columns of one token. The
// register accumulators follow dot4's exact FMA and shuffle order. At
// low occupancy independent column blocks expose more memory parallelism
// than staging the residual for eight columns behind a block barrier.
template <int width, int Splits>
__global__ void dot_columns(const BF* r, const float* fn, float* dot, float* square) {
  constexpr int count = width / Splits;
  const int lane = threadIdx.x % 32, column = blockIdx.z * 2 + threadIdx.x / 32;
  const int start = count * blockIdx.y;
  float acc = 0, ss = 0;
#pragma unroll 32
  for (int j = lane; j < count; j += 32) {
    const float w = fn[column * width + start + j];
    const float v = float(r[width * blockIdx.x + start + j]);
    acc = fmaf(v, w, acc);
    if (!column) ss = fmaf(v, v, ss);
  }
  const int part = blockIdx.y * gridDim.x + blockIdx.x;
  acc = warp_sum(acc);
  if (!lane) dot[part * 24 + column] = acc;
  if (!column) {
    ss = warp_sum(ss);
    if (!lane) square[part] = ss;
  }
}

// Small-batch boundary: each block reduces one split of one token.
// A warp handles one weight row and reuses the residual from shared memory.
template <int Outputs = 3>
__global__ void dot4(const BF* r, const float* fn, float* dot, float* square, int width) {
  extern __shared__ float cache[];
  const int begin = width * blockIdx.y / gridDim.y;
  const int count = width * (blockIdx.y + 1) / gridDim.y - begin;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int part = blockIdx.y * gridDim.x + blockIdx.x;
  for (int i = threadIdx.x; i < count; i += blockDim.x) cache[i] = float(r[width * blockIdx.x + begin + i]);
  __syncthreads();
  float acc[Outputs] = {}, ss = 0;
  // Issue independent weight loads ahead of the ordered accumulation.
#pragma unroll 8
  for (int j = lane; j < count; j += 32) {
    const float v = cache[j];
    if (warp == 0 && !blockIdx.z) ss = fmaf(v, v, ss);
#pragma unroll
    for (int k = 0; k < Outputs; ++k) acc[k] = fmaf(v, fn[(warp + 8 * (k + blockIdx.z)) * width + begin + j], acc[k]);
  }
  if (!warp && !blockIdx.z) {
    ss = warp_sum(ss);
    if (!lane) square[part] = ss;
  }
#pragma unroll
  for (int k = 0; k < Outputs; ++k) {
    float sum = warp_sum(acc[k]);
    if (!lane) dot[part * 24 + warp + 8 * (k + blockIdx.z)] = sum;
  }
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

__device__ float sum4(float v, int stride) {
  v += __shfl_xor_sync(0xffff, v, 2 * stride);
  return v + __shfl_xor_sync(0xffff, v, stride);
}

// Warp 0 normalizes the mixing matrix. Remaining warps compute the
// weighted residual, preserving the BF16 boundary before output scaling.
template <int Decode, int Width = 0, int Parts = 0, bool Prefetch = false>
__global__ void mix4(const float* dot, const float* sq, const BF* r, const float* scale, const float* base,
                     const BF* weight, void* input, float* post, float* combine, int h, int splits,
                     float rms_eps, float eps, float factor, int steps, bool split_sinkhorn) {
  __shared__ float values[24], pre[4], partial[8];
  const int i = threadIdx.x;
  const I t = blockIdx.x, n = gridDim.x;
  float v = 0, s = 0;
  // For short grids there are too few blocks to cover the latency of
  // fetching four residual rows and the RMS scale. Overlap those reads
  // with the independent projection reduction. Each copy is 16 bytes.
  __shared__ __align__(16) BF staged[Prefetch ? 5 * Width : 1];
  if constexpr (Prefetch) {
    static_assert(!Decode && Parts && Width > 0);
    if (i >= 32) {
#pragma unroll
      for (int j = (i - 32) * 8; j < 5 * Width; j += 256 * 8) {
        const BF* src = j < 4 * Width ? r + t * 4 * Width + j : weight + (j - 4 * Width);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     : : "r"(unsigned(__cvta_generic_to_shared(staged + j))), "l"(src) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  if constexpr (Parts) {
    // Split loads among the residual warps. Preserve split order exactly.
    __shared__ float tile[Parts][25];
    const int lane = i % 32;
    if (i < 256) {
#pragma unroll
      for (int k = i / 32; k < Parts; k += 8) {
        if (lane < 24) tile[k][lane] = dot[(k * n + t) * 24 + lane];
        if (lane == 24) tile[k][lane] = sq[k * n + t];
      }
    }
    __syncthreads();
    if (i < 32) {
#pragma unroll
      for (int k = 0; k < Parts; ++k) v += tile[k][min(i, 24)];
      s = __shfl_sync(0xffffffff, v, 24);
    }
  }
  if constexpr (Decode) {
    // Stage all decode splits concurrently. Lane 24 reduces the square sums
    // while lanes 0..23 reduce their columns in the same split order.
    __shared__ float tile[Decode][25];
    const int lane = i % 32;
#pragma unroll
    for (int k = i / 32; k < Decode; k += 8) {
      if (lane < 24) tile[k][lane] = dot[(k * n + t) * 24 + lane];
      if (lane == 24) tile[k][lane] = sq[k * n + t];
    }
    __syncthreads();
    if (i >= 32) return;
#pragma unroll
    for (int k = 0; k < Decode; ++k) v += tile[k][min(i, 24)];
    s = __shfl_sync(0xffffffff, v, 24);
  }
  if (i < 24) {
    if constexpr (!Decode && !Parts) {
      // Issue loads in groups to hide memory latency for a single active
      // request. Accumulate in split order even for decode.
      int k = 0;
      for (; k + 16 <= splits; k += 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          v += dot[((k + j) * n + t) * 24 + i];
          if (sq) s += sq[(k + j) * n + t];
        }
      }
      for (; k < splits; ++k) {
        v += dot[(k * n + t) * 24 + i];
        if (sq) s += sq[k * n + t];
      }
    }
    if (sq) {
      float variance = fmaf(s, 1.f / (4 * h), rms_eps);
      v *= Width != 0 ? rsqrtf(variance) : __fdividef(1.f, approx_sqrt(variance));
    }
    values[i] = fmaf(v, scale[min(i / 4, 2)], base[i]);
    if (i < 8) {
      const float gate = (Width != 0 || split_sinkhorn) ? 1.f / (1.f + expf(-values[i]))
                                       : __fdividef(1.f, 1.f + __expf(-values[i]));
      if (i < 4) {
        pre[i] = gate + eps;
        if (!r) static_cast<float*>(input)[t * 4 + i] = pre[i];
      } else {
        post[t * 4 + i - 4] = factor * gate;
      }
    }
  }
  if constexpr (Prefetch) asm volatile("cp.async.wait_group 0;" ::: "memory");
  if constexpr (Decode) __syncwarp();
  else __syncthreads();
  if (i < 16) {
    float v = values[i + 8];
    float peak = fmaxf(v, __shfl_xor_sync(0xffff, v, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffff, peak, 2));
    // The striped fused RMS kernel and standalone Sinkhorn use
    // CUDA expf and rounded division for each normalization.
    if (Width != 0 || split_sinkhorn) {
      v = expf(v - peak);
      v = v / sum4(v, 1) + eps;
      v /= sum4(v, 4) + eps;
      for (int k = 1; k < steps; ++k) {
        v /= sum4(v, 1) + eps;
        v /= sum4(v, 4) + eps;
      }
    } else {
      v = __expf(v - peak);
      v = fmaf(v, __fdividef(1.f, sum4(v, 1)), eps);
      v = __fdividef(v, sum4(v, 4) + eps);
      // The staged variant is dispatched only for the 20-iteration
      // Sinkhorn configuration. Preserve every normalization step.
      for (int k = 1; k < (Prefetch ? 20 : steps); ++k) {
        v = __fdividef(v, sum4(v, 1) + eps);
        v = __fdividef(v, sum4(v, 4) + eps);
      }
    }
    combine[t * 16 + i] = v;
  }
  if (!r || i < 32) return;
  const int lane = i - 32;
  BF* out = static_cast<BF*>(input) + t * h;
  // Each stripe contributes four elements per lane. Hold the rounded BF16
  // values until the warp reductions finish, avoiding an extra round trip.
  const BF* residual = Prefetch ? staged : r + t * 4 * h;
  const BF* gain = Prefetch ? staged + 4 * Width : weight;
  BF rounded[Width ? Width / 256 : 1];
  if constexpr (Width != 0) {
    static_assert(Width % 1024 == 0);
    // Each of the 1024 positions first accumulates across all stripes.
    // Preserve the reference's alternating halves, then reduce 64 lanes.
    __shared__ float squares[1024];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + j * 256;
      float sum = 0;
#pragma unroll
      for (int stripe = 0; stripe < Width / 1024; ++stripe) {
        const int d = stripe * 1024 + col;
        float a = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) a = fmaf(pre[k], float(residual[k * Width + d]), a);
        sum = fmaf(a, a, sum);
        rounded[stripe * 4 + j] = BF(a);
      }
      squares[col] = sum;
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (lane < 64) {
      float sum = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sum += squares[lane * 8 + j];
        sum += squares[lane * 8 + 512 + j];
      }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      squares[lane] = sum;
      asm volatile("bar.sync 2, 64;" ::: "memory");
      sum += squares[lane ^ 32];
#pragma unroll
      for (int k = 16; k; k /= 2) sum += __shfl_xor_sync(0xffffffff, sum, k);
      if (lane == 0) partial[0] = rsqrtf(sum / Width + rms_eps);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int j = 0; j < Width / 256; j++) {
      int col = lane + 256 * j;
      out[col] = weight ? BF(float(rounded[j]) * partial[0] * float(gain[col])) : rounded[j];
    }
    return;
  }
  float ss = 0;
  for (int j = lane; j < (Width ? Width : h); j += 256) {
    float a = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) a = fmaf(pre[k], float(residual[k * h + j]), a);
    if constexpr (Width) rounded[j / 256] = BF(a);
    else out[j] = BF(a);
    ss = fmaf(a, a, ss);
  }
  if (!weight) {
    if constexpr (Width) {
#pragma unroll
      for (int j = lane; j < Width; j += 256) out[j] = rounded[j / 256];
    }
    return;
  }
  ss = warp_sum(ss);
  if (!(lane % 32)) partial[lane / 32] = ss;
  asm volatile("bar.sync 1, 256;" ::: "memory");
  ss = warp_sum(lane % 32 < 8 ? partial[lane % 32] : 0.f);
  const float inv = rsqrtf(ss / h + rms_eps);
  for (int j = lane; j < (Width ? Width : h); j += 256) {
    BF value;
    if constexpr (Width) value = rounded[j / 256];
    else value = out[j];
    out[j] = BF(float(value) * inv * float(gain[j]));
  }
}

void same_device(const Tensor& x, std::initializer_list<const Tensor*> tensors) {
  for (auto t : tensors) TORCH_CHECK(t->is_contiguous() && t->device() == x.device());
}
}  // namespace

void mhc_post(const Tensor& x, const Tensor& r, const Tensor& post, const Tensor& combine,
              const Tensor& out) {
  const c10::cuda::CUDAGuard guard(r.device());
  same_device(r, {&x, &r, &post, &combine, &out});
  const auto n = r.size(0), h = r.size(-1);
  TORCH_CHECK(r.numel() == n * 4 * h && x.numel() == n * h && post.numel() == n * 4 &&
              combine.numel() == n * 16 && out.sizes() == r.sizes());
  if (!n) return;
  const auto* policy = native_shapes::mhc(h);
  const int vector_rows = policy ? policy->vector_min_rows : native_shapes::mhc_vector_min_rows;
  if (n >= vector_rows && h % 8 == 0 && aligned8(x) && aligned8(r) && aligned8(out)) {
    post_vectors<<<n * ((h + 1023) / 1024), 128, 0, stream(r)>>>(
        reinterpret_cast<const Values8*>(bf(x)), reinterpret_cast<const Values8*>(bf(r)),
        post.data_ptr<float>(), combine.data_ptr<float>(), reinterpret_cast<Values8*>(bf(out)), h / 8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  post4<<<dim3(n, (h + 255) / 256), 256, 0, stream(r)>>>(bf(x), bf(r), post.data_ptr<float>(),
                                                         combine.data_ptr<float>(), bf(out), h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mhc_post_project(const Tensor& x, const Tensor& r, const Tensor& post, const Tensor& combine,
                      const Tensor& fn, const Tensor& out, const Tensor& partial, const Tensor& square) {
  const auto n = r.size(0), h = r.size(-1), splits = square.size(0);
  const auto* policy = native_shapes::mhc(h);
  if (!native_shapes::columns(h, splits, [&]<int H, int Parts, int>() {
      const c10::cuda::CUDAGuard guard(r.device());
      same_device(r, {&x, &r, &post, &combine, &fn, &out, &partial, &square});
      TORCH_CHECK(n > 0 && policy && n <= policy->fused_rows && r.numel() == n * 4 * h && x.numel() == n * h &&
                  post.numel() == n * 4 && combine.numel() == n * 16 && out.sizes() == r.sizes() &&
                  fn.numel() == 24 * 4 * h && partial.numel() == splits * n * 24 && square.numel() == splits * n);
      constexpr int columns = 3;
      post_project<H, Parts, columns><<<dim3(n, splits, 24 / columns), 256, 0, stream(r)>>>(
          bf(x), bf(r), post.data_ptr<float>(), combine.data_ptr<float>(), fn.data_ptr<float>(), bf(out),
          partial.data_ptr<float>(), square.data_ptr<float>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
  })) {
    mhc_post(x, r, post, combine, out);
    mhc_dot(out, fn, partial, square);
  }
}

void mhc_dot(const Tensor& r, const Tensor& fn, const Tensor& partial, const Tensor& square) {
  const c10::cuda::CUDAGuard guard(r.device());
  same_device(r, {&r, &fn, &partial, &square});
  const auto n = r.size(0), width = 4 * r.size(-1), splits = square.size(0);
  TORCH_CHECK(splits > 0 && width <= 8192 * splits && n > 0 && r.numel() == n * width &&
              fn.numel() == width * 24 && partial.numel() == n * 24 * splits && square.numel() == n * splits);
  bool launched = false;
  native_shapes::tensor(r.size(-1), [&]<int H>(const auto& policy, bool) {
    if (splits != policy.decode_splits() || n > policy.decode_rows) return;
    const int warps = 4 + (std::min<int64_t>(n, 16) + 2) / 3;
    auto project = aligned8(r) && aligned8(fn) ? hc_small<4 * H, true> : hc_small<4 * H, false>;
    project<<<dim3((n + 15) / 16, splits, 3), warps * 32, 0, stream(r)>>>(
        bf(r), fn.data_ptr<float>(), partial.data_ptr<float>(), square.data_ptr<float>(), n);
    launched = true;
  });
  native_shapes::columns(r.size(-1), splits, [&]<int H, int Parts, int Blocks>() {
    if (n * splits > Blocks) return;
    dot_columns<4 * H, Parts><<<dim3(n, splits, 12), 64, 0, stream(r)>>>(
        bf(r), fn.data_ptr<float>(), partial.data_ptr<float>(), square.data_ptr<float>());
    launched = true;
  });
  if (launched) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const bool separate = native_shapes::separate(r.size(-1), n * splits);
  auto project = separate ? dot4<1> : dot4<3>;
  project<<<dim3(n, splits, separate ? 3 : 1), 256, ((width + splits - 1) / splits) * sizeof(float), stream(r)>>>(
      bf(r), fn.data_ptr<float>(), partial.data_ptr<float>(), square.data_ptr<float>(), width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// H100 MHC projection. Each CTA owns 64 residual rows, 24 outputs and
// one K split. Stage the next 64 columns while tensor cores consume the
// current stripe. Each 128-byte row is swizzled at 16-byte granularity.
__device__ __forceinline__ void hc_copy(int4* dst, const int4* src, bool valid) {
  unsigned addr = __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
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

// The pre-from-previous path needs only the coefficients. Reduce K
// partitions and normalize in the same warp that runs Sinkhorn.
void mhc_stats(const Tensor& dot, const Tensor& sq, const Tensor& scale, const Tensor& base,
               const Tensor& pre, const Tensor& post, const Tensor& combine, int hidden,
               float rms_eps, float eps, int steps, bool split_sinkhorn) {
  const c10::cuda::CUDAGuard guard(dot.device());
  same_device(dot, {&dot, &sq, &scale, &base, &pre, &post, &combine});
  const auto n = post.size(0), splits = sq.size(0);
  TORCH_CHECK(n > 0 && splits > 0 && hidden > 0 && post.numel() == n * 4 &&
              pre.numel() == n * 4 && combine.numel() == n * 16 && scale.numel() == 3 &&
              base.numel() == 24 && dot.numel() == n * splits * 24 && sq.numel() == n * splits);
  bool decode = false;
  auto kernel = mix4<false>;
  native_shapes::tensor(hidden, [&]<int H>(const auto& policy, bool) {
    decode = splits == policy.decode_splits() && n <= policy.decode_rows;
    if (decode) kernel = mix4<4 * H / 256>;
  });
  kernel<<<n, decode ? 256 : 32, 0, stream(dot)>>>(
      dot.data_ptr<float>(), sq.data_ptr<float>(), nullptr, scale.data_ptr<float>(), base.data_ptr<float>(),
      nullptr, pre.data_ptr<float>(), post.data_ptr<float>(), combine.data_ptr<float>(), hidden,
      splits, rms_eps, eps, 2.f, steps, split_sinkhorn);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mhc_mix(const Tensor& dot, const Tensor& sq, const Tensor& r, const Tensor& scale, const Tensor& base,
             const Tensor& weight, const Tensor& input, const Tensor& post, const Tensor& combine,
             float rms_eps, float eps, float factor, int steps) {
  const c10::cuda::CUDAGuard guard(dot.device());
  same_device(dot, {&dot, &scale, &base, &input, &post, &combine});
  const auto n = post.size(0), splits = sq.defined() ? sq.size(0) : 1;
  const auto h = r.defined() ? r.size(-1) : 0;
  TORCH_CHECK(post.numel() == n * 4 && combine.numel() == n * 16 && scale.numel() == 3 &&
              base.numel() == 24 && dot.numel() == n * splits * 24 && r.defined() == sq.defined());
  if (r.defined()) {
    same_device(dot, {&r, &sq});
    TORCH_CHECK(sq.numel() == n * splits && r.numel() == n * 4 * h && input.numel() == n * h);
  } else
    TORCH_CHECK(input.numel() == n * 4);
  if (weight.defined()) {
    same_device(dot, {&weight});
    TORCH_CHECK(weight.numel() == h);
  }
  if (!n) return;
  auto mix = mix4<false>;
  switch (h) {
#include "mix4.inc"
  }
  mix<<<n, h ? 288 : 32, 0, stream(dot)>>>(
      dot.data_ptr<float>(), sq.defined() ? sq.data_ptr<float>() : nullptr, h ? bf(r) : nullptr,
      scale.data_ptr<float>(), base.data_ptr<float>(), weight.defined() ? bf(weight) : nullptr,
      h ? static_cast<void*>(bf(input)) : static_cast<void*>(input.data_ptr<float>()), post.data_ptr<float>(),
      combine.data_ptr<float>(), h, splits, rms_eps, eps, factor, steps, !h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// At most 64 pairs. Assign a block range to the first occurrence of
// each expert, with the inactive expert (-1) sorted to the front.
__global__ void align64(const int* ids, int* sorted, int* experts, int* count, int n, int block) {
  __shared__ int bucket[64], span[64];
  const int i = threadIdx.x;
  bucket[i] = i < n ? ids[i] : -2;
  __syncthreads();
  int rank = 0, size = 0;
  for (int j = 0; j < n; ++j) {
    const bool match = bucket[j] == bucket[i];
    rank += match && j < i;
    size += match;
  }
  span[i] = rank ? 0 : (size + block - 1) / block;
  __syncthreads();
  int first = 0, total = 0, inactive = 0;
  for (int j = 0; j < n; ++j) {
    if (bucket[j] < bucket[i]) first += span[j];
    if (bucket[j] == -1) inactive += span[j];
    total += span[j];
  }
  if (!i) {
    count[0] = total * block;
    count[1] = inactive;
  }
  for (int j = i; j < total * block; j += 64) sorted[j] = n;
  __syncthreads();
  if (i < n) {
    sorted[first * block + rank] = i;
    for (int j = 0; j < span[i]; ++j) experts[first + j] = bucket[i];
  }
}

template <class T>
__global__ void scatter_rows(const T* x, T* out, const int* map, int k, int width, I rows) {
  const I slot = blockIdx.x, dest = map[slot];
  if (dest < 0 || dest >= rows) return;
  for (int i = threadIdx.x; i < width; i += blockDim.x) out[dest * width + i] = x[slot / k * width + i];
}

template <bool Vector>
__global__ void clamped_silu(const BF* x, BF* out, int width, I stride, float limit, const int* live_rows) {
  // EP graphs allocate the worst-case route count. The last expert
  // offset is the device-side size of the initialized prefix.
  if (live_rows && int(blockIdx.x) >= *live_rows) return;
  x += stride * blockIdx.x;
  out += I(width) * blockIdx.x;
  auto apply = [limit](BF gate, BF up) {
    float g = fminf(float(gate), limit);
    float v = fmaxf(-limit, fminf(float(up), limit));
    BF activated = BF(g / (1.f + __expf(-g)));
    return BF(float(activated) * v);
  };
  if constexpr (Vector) {
    for (int i = threadIdx.x; i < width / 8; i += blockDim.x) {
      auto g = reinterpret_cast<const Values8*>(x)[i];
      auto u = reinterpret_cast<const Values8*>(x + width)[i];
      Values8 v;
#pragma unroll
      for (int j = 0; j < 8; ++j) v.v[j] = apply(g.v[j], u.v[j]);
      reinterpret_cast<Values8*>(out)[i] = v;
    }
  } else {
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[i] = apply(x[i], x[i + width]);
  }
}
}  // namespace

void align_small(const Tensor& ids, const Tensor& sorted, const Tensor& experts, const Tensor& count,
                 int block) {
  const c10::cuda::CUDAGuard guard(ids.device());
  same_device(ids, {&ids, &sorted, &experts, &count});
  TORCH_CHECK(ids.numel() <= 64 && block > 0 && count.numel() == 2 && sorted.numel() >= ids.numel() * block &&
              experts.numel() >= ids.numel());
  align64<<<1, 64, 0, stream(ids)>>>(ids.data_ptr<int>(), sorted.data_ptr<int>(), experts.data_ptr<int>(),
                                     count.data_ptr<int>(), ids.numel(), block);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute(const Tensor& x, const Tensor& out, const Tensor& map, int k) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &out, &map});
  TORCH_CHECK(k > 0 && x.dim() == 2 && out.dim() == 2 && out.size(1) == x.size(1) &&
              map.numel() == k * x.size(0));
  if (!map.numel()) return;
  if (x.size(1) % 8 == 0 && aligned8(x) && aligned8(out)) {
    scatter_rows<<<map.numel(), 128, 0, stream(x)>>>(
        reinterpret_cast<const Values8*>(bf(x)), reinterpret_cast<Values8*>(bf(out)),
        map.data_ptr<int>(), k, x.size(1) / 8, out.size(0));
  } else {
    scatter_rows<<<map.numel(), 256, 0, stream(x)>>>(bf(x), bf(out), map.data_ptr<int>(), k, x.size(1),
                                                     out.size(0));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void activate(const Tensor& x, const Tensor& out, float limit, const Tensor& live_rows) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&out});
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.size(1) == 2 * out.size(-1) &&
              x.numel() == 2 * out.numel() && limit > 0);
  if (!x.numel()) return;
  if (live_rows.defined()) TORCH_CHECK(live_rows.device() == x.device() && live_rows.numel() == 1);
  auto kernel = aligned8(x) && aligned8(out) && x.stride(0) % 8 == 0 && out.size(-1) % 8 == 0
                    ? clamped_silu<true> : clamped_silu<false>;
  kernel<<<x.size(0), 256, 0, stream(x)>>>(
      bf(x), bf(out), out.size(-1), x.stride(0), limit,
      live_rows.defined() ? live_rows.data_ptr<int>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
struct Counts {
  I data[64];
};
__global__ void send_counts(Counts values, I* dst, int n) {
  if (threadIdx.x < n) dst[threadIdx.x] = values.data[threadIdx.x];
}
template <class T>
__global__ void slice_copy(T* dest, const T* src, const I* start, const I* count, bool from, I chunk,
                           I src_rows, I dst_rows) {
  const I pos = *start;
  // Idle ranks still replay the graph. Overwrite padding on every launch
  // so an old active slot cannot leak into a later request.
  const I step = I(blockDim.x) * gridDim.x;
  const I first = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (from) {
    const I live = pos >= 0 && pos < src_rows ? min(*count, src_rows - pos) : 0;
    for (I j = first; j < dst_rows * chunk; j += step)
      dest[j] = j < live * chunk ? src[pos * chunk + j] : T{};
  } else {
    if (pos < 0 || pos >= dst_rows) return;
    const I n = min(*count, min(src_rows, dst_rows - pos)) * chunk;
    for (I j = first; j < n; j += step) dest[pos * chunk + j] = src[j];
  }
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
template <class Src, class Dst>
__global__ void write_latent(const Src* x, Dst* out, Indices loc, I n, I in_stride, I out_stride, int h) {
  const I t = blockIdx.x, row = loc[t];
  if (row <= 0 || row >= n) return;
  for (int j = threadIdx.x; j < h; j += blockDim.x) out[row * out_stride + j] = Dst(x[t * in_stride + j]);
}
__device__ F8 scale_fp8(BF x, float scale, bool tensor) {
  float v = tensor ? __fdiv_rn(float(x), float(BF(scale))) : float(x) * __fdiv_rn(1.f, scale);
  return F8(float(BF(v)));
}
__global__ void prefix_store(const BF* k, const BF* v, F8* kc, F8* vc, Indices loc, Indices commit, int width,
                             I rows, I ks, I vs, I kcs, I vcs, int h, float sk, float sv, bool tk, bool tv) {
  const I t = blockIdx.x;
  if (t % width >= commit[t / width]) return;
  const I row = loc[t];
  if (row < 0 || row >= rows) return;
  for (int j = threadIdx.x; j < h; j += blockDim.x) {
    kc[row * kcs + j] = scale_fp8(k[t * ks + j], sk, tk);
    vc[row * vcs + j] = scale_fp8(v[t * vs + j], sv, tv);
  }
}
}  // namespace

void token_counts(const Tensor& out, const int64_t* values, int n) {
  const c10::cuda::CUDAGuard guard(out.device());
  TORCH_CHECK(out.is_contiguous() && out.numel() == n);
  for (int i = 0; i < n; i += 64) {
    Counts c{};
    const int size = std::min(n - i, 64);
    for (int j = 0; j < size; ++j) {
      TORCH_CHECK(values[i + j] >= 0 && values[i + j] <= (INT64_MAX - 3) / 16);
      c.data[j] = values[i + j];
    }
    send_counts<<<1, 64, 0, stream(out)>>>(c, out.data_ptr<I>() + i, size);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_rows(const Tensor& dst, const Tensor& src, const Tensor& offset, const Tensor& count, bool from) {
  const c10::cuda::CUDAGuard guard(src.device());
  same_device(src, {&dst, &src, &offset, &count});
  TORCH_CHECK(offset.numel() == 1 && count.numel() == 1 && dst.scalar_type() == src.scalar_type() &&
              dst.sizes().slice(1) == src.sizes().slice(1));
  if (!dst.numel()) return;
  if (!src.numel()) {
    if (from) dst.zero_();
    return;
  }
  const I bytes = src.numel() / src.size(0) * src.element_size();
  auto launch = [&](auto* p) {
    using T = std::remove_pointer_t<decltype(p)>;
    const I chunk = bytes / sizeof(T);
    const I rows = from ? dst.size(0) : std::min(dst.size(0), src.size(0));
    int blocks = std::min<I>(4096, (rows * chunk + 255) / 256);
    slice_copy<<<blocks, 256, 0, stream(src)>>>(static_cast<T*>(dst.data_ptr()), p, offset.data_ptr<I>(),
                                                count.data_ptr<I>(), from, chunk, src.size(0), dst.size(0));
  };
  if ((bytes | uintptr_t(src.data_ptr()) | uintptr_t(dst.data_ptr())) % 16 == 0)
    launch(static_cast<uint4*>(src.data_ptr()));
  else
    launch(static_cast<unsigned char*>(src.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cache_latent(const Tensor& buffer, const Tensor& key, const Tensor& loc, int width) {
  const c10::cuda::CUDAGuard guard(key.device());
  same_device(key, {&loc});
  TORCH_CHECK(key.device() == buffer.device() && key.size(0) == loc.numel() && key.stride(-1) == 1 &&
              buffer.stride(-1) == 1 && buffer.stride(0) >= width && key.numel() == loc.numel() * width);
  if (!loc.numel()) return;
  auto launch = [&](auto* x, auto* out) {
    write_latent<<<loc.numel(), 256, 0, stream(key)>>>(x, out, Indices(loc), buffer.size(0), key.stride(0),
                                                       buffer.stride(0), width);
  };
  if (buffer.scalar_type() == at::kBFloat16)
    launch(bf(key), bf(buffer));
  else if (key.scalar_type() == at::kFloat)
    launch(key.data_ptr<float>(), fp8(buffer));
  else if (key.scalar_type() == at::kBFloat16)
    launch(bf(key), fp8(buffer));
  else
    launch(fp8(key), fp8(buffer));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cache_prefix(const Tensor& k, const Tensor& v, const Tensor& kc, const Tensor& vc, const Tensor& loc,
                  const Tensor& commit, int h, float sk, float sv, bool tk, bool tv) {
  const c10::cuda::CUDAGuard guard(k.device());
  same_device(k, {&k, &v, &loc, &commit});
  TORCH_CHECK(kc.device() == k.device() && vc.device() == k.device() && kc.size(0) == vc.size(0) &&
              loc.dim() == 2 && commit.numel() >= loc.size(0) && k.size(0) >= loc.numel() &&
              v.size(0) >= loc.numel() && k.stride(0) >= h && v.stride(0) >= h && kc.stride(0) >= h &&
              vc.stride(0) >= h);
  if (!loc.numel()) return;
  prefix_store<<<loc.numel(), 256, 0, stream(k)>>>(
      bf(k), bf(v), fp8(kc), fp8(vc), Indices(loc), Indices(commit), loc.size(1), kc.size(0), k.stride(0),
      v.stride(0), kc.stride(0), vc.stride(0), h, sk, sv, tk, tv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__global__ void draft_block(const I* bonus, const I* prefix, const I* req, const int* table, I* ids, I* pos,
                            I* loc, I mask, int bs, int ps, int rs, int stride, int width, int rows,
                            int size) {
  const I b = blockIdx.x, r = req[b * rs];
  for (int j = threadIdx.x; j < size; j += blockDim.x) {
    const I i = b * size + j, p = prefix[b * ps] + j;
    ids[i] = j == 0 ? bonus[b * bs] : mask;
    pos[i] = p;
    loc[i] = r >= 0 && r < rows && p >= 0 && p < width ? table[r * stride + p] : 0;
  }
}
__global__ void accept_draft(const I* x, const I* y, int* accepted, int* committed, I* bonus, I* output,
                             const I* prefix, I* next, int stride, int width, int y_width) {
  const I b = blockIdx.x;
  int matched = 0;
  while (matched + 1 < width && x[b * width + matched + 1] == y[b * y_width + matched]) ++matched;
  const I token = y[b * y_width + matched];
  if (!threadIdx.x) {
    accepted[b] = matched;
    committed[b] = matched + 1;
    bonus[b] = token;
    next[b] = prefix[b * stride] + matched + 1;
  }
  for (int j = threadIdx.x; j < width; j += blockDim.x)
    output[b * width + j] = j == matched ? token : (j + 1 < width ? x[b * width + j + 1] : 0);
}
__global__ void grouped_conv(const BF* x, const BF* delta, const BF* base, BF* out, int width, I xs, I ds,
                             I ts, I bs, I os, int block, int group, int taps) {
  const I row = blockIdx.x;
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j >= width) return;
  float y = 0;
  for (int t = 0; t < taps && t <= row % block; ++t) {
    float a = float(base[t * bs + j]) + float(delta[row * ds + t * ts + j / group]);
    y = fmaf(a, float(x[(row - t) * xs + j]), y);
  }
  out[row * os + j] = BF(y);
}
__global__ void walk(const float* scores, const I* ids, const float* uniforms, const float* temp,
                     const bool* greedy, I* chosen, float* prob, int slots, int k) {
  const I b = blockIdx.x;
  int prev = 0, lane = threadIdx.x;
  for (int slot = 0; slot < slots; ++slot) {
    const I i = b * slots + slot;
    float val = lane < k ? scores[(i * k + prev) * k + lane] : -CUDART_INF_F;
    if (!greedy[b]) val /= temp[b];
    float peak = val;
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float p;
    if (greedy[b]) {
      const auto nan = __ballot_sync(0xffffffff, isnan(val));
      const auto hit = __ballot_sync(0xffffffff, val == peak);
      prev = __ffs(nan ? nan : hit) - 1;
      p = float(lane == prev);
    } else {
      float e = __expf(val - peak);
      p = e / warp_sum(e);
      float cdf = p;
      for (int d = 1; d < 32; d *= 2) {
        float inc = __shfl_up_sync(0xffffffff, cdf, d);
        if (lane >= d) cdf += inc;
      }
      prev = min(k - 1, __popc(__ballot_sync(0xffffffff, lane < k && uniforms[i] >= cdf)));
    }
    if (lane < k) prob[i * k + lane] = p;
    if (lane == 0) chosen[i] = ids[i * k + prev];
  }
}
}  // namespace

void draft_prepare(const Tensor& bonus, const Tensor& prefix, const Tensor& req, const Tensor& table,
                   const Tensor& ids, const Tensor& pos, const Tensor& loc, int64_t mask) {
  const c10::cuda::CUDAGuard guard(bonus.device());
  same_device(bonus, {&ids, &pos, &loc});
  TORCH_CHECK(prefix.dim() == 1 && req.dim() == 1 && bonus.dim() == 1 && prefix.numel() >= bonus.numel() &&
              req.numel() >= bonus.numel() && ids.size(0) == bonus.numel() && ids.sizes() == loc.sizes() &&
              pos.sizes() == ids.sizes() && table.dim() == 2 && table.stride(1) == 1);
  if (!bonus.numel()) return;
  draft_block<<<bonus.numel(), 32, 0, stream(bonus)>>>(
      bonus.data_ptr<I>(), prefix.data_ptr<I>(), req.data_ptr<I>(), table.data_ptr<int>(), ids.data_ptr<I>(),
      pos.data_ptr<I>(), loc.data_ptr<I>(), mask, bonus.stride(0), prefix.stride(0), req.stride(0),
      table.stride(0), table.size(1), table.size(0), ids.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void draft_accept(const Tensor& x, const Tensor& y, const Tensor& accepted, const Tensor& committed,
                  const Tensor& bonus, const Tensor& out, const Tensor& prefix, const Tensor& next) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &y, &accepted, &committed, &bonus, &out, &next});
  const auto n = x.size(0);
  TORCH_CHECK(x.size(1) > 0 && y.size(0) == n && y.size(1) >= x.size(1) && out.sizes() == x.sizes() &&
              prefix.numel() >= n && next.numel() >= n && accepted.numel() >= n && committed.numel() >= n &&
              bonus.numel() >= n);
  if (!n) return;
  accept_draft<<<n, 32, 0, stream(x)>>>(x.data_ptr<I>(), y.data_ptr<I>(), accepted.data_ptr<int>(),
                                        committed.data_ptr<int>(), bonus.data_ptr<I>(), out.data_ptr<I>(),
                                        prefix.data_ptr<I>(), next.data_ptr<I>(), prefix.stride(0), x.size(1),
                                        y.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void draft_conv(const Tensor& x, const Tensor& delta, const Tensor& base, const Tensor& out, int block,
                int group, int taps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(out.sizes() == x.sizes() && out.stride(1) == 1 && block > 0 && group > 0 && taps > 0);
  if (!x.numel()) return;
  grouped_conv<<<dim3(x.size(0), (x.size(1) + 255) / 256), 256, 0, stream(x)>>>(
      bf(x), bf(delta), bf(base), bf(out), x.size(1), x.stride(0), delta.stride(0), delta.stride(1),
      base.stride(0), out.stride(0), block, group, taps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void draft_walk(const Tensor& scores, const Tensor& ids, const Tensor& uniforms, const Tensor& temp,
                const Tensor& greedy, const Tensor& chosen, const Tensor& prob) {
  const c10::cuda::CUDAGuard guard(ids.device());
  same_device(ids, {&scores, &ids, &uniforms, &temp, &greedy, &chosen, &prob});
  TORCH_CHECK(ids.size(2) > 0 && ids.size(2) <= 32);
  if (!ids.size(0)) return;
  walk<<<ids.size(0), 32, 0, stream(ids)>>>(
      scores.data_ptr<float>(), ids.data_ptr<I>(), uniforms.data_ptr<float>(), temp.data_ptr<float>(),
      greedy.data_ptr<bool>(), chosen.data_ptr<I>(), prob.data_ptr<float>(), ids.size(1), ids.size(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__global__ void layout(const int* pages, const int* offsets, const int* sizes, const int* starts,
                       const int* lengths, const int* pooled, int* concat, int* ks, int* ke, int pitch,
                       int pool) {
  const int b = blockIdx.x, p = offsets[b], q = starts[b];
  for (int j = threadIdx.x; j < sizes[b]; j += blockDim.x)
    concat[p + j] = pages[I(b) * pitch + j * pool] / pool;
  for (int j = threadIdx.x; j < lengths[b]; j += blockDim.x) {
    ks[q + j] = 64 * p;
    ke[q + j] = min(64 * p + pooled[q + j], 64 * (p + sizes[b]));
  }
}
__global__ void plan(const int* start, const I* req, const int* pages, I* requests, int* ws, int* first,
                     I* loc, int* lengths, int* pooled, int width, int pool, int cols, int groups) {
  const I b = blockIdx.x;
  const int pos = start[b], base = pos / pool;
  if (!threadIdx.x) {
    requests[b] = req[b];
    ws[b] = pos;
    first[b] = base * pool;
  }
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    lengths[b * width + j] = pos + j + 1;
    pooled[b * width + j] = (pos + j + 1) / pool;
  }
  for (int j = threadIdx.x; j < groups; j += blockDim.x) {
    int id = base + j;
    I packed = pages[b * width * cols + min(max(id / 64 * pool, 0), cols - 1)] / pool;
    loc[b * groups + j] = packed * 64 + id % 64;
  }
}
__global__ void gather_pool(const unsigned char* buf, const int* pages, unsigned char* key, float* scales,
                            I stride, I rows) {
  const I row = blockIdx.x, p = pages[row / 64];
  if (p < 0 || p >= rows) return;
  auto page = buf + p * stride;
  key[row * 128 + threadIdx.x] = page[(row % 64) * 128 + threadIdx.x];
  if (!threadIdx.x) scales[row] = reinterpret_cast<const float*>(page + 64 * 128)[row % 64];
}
struct Pool {
  BF* tk;
  BF* ts;
  const BF* k;
  const BF* s;
  I tail, requests;
  __device__ void put(I req, int pos, I src) const {
    I idx = (req * tail + pos % tail) * 128 + threadIdx.x;
    tk[idx] = k[src * 128 + threadIdx.x];
    ts[idx] = s[src * 128 + threadIdx.x];
  }
};
__global__ void scatter_pool(Pool a, const I* req, const int* dst, const I* src, const int* len) {
  I b = blockIdx.x;
  if (blockIdx.y < len[b] && req[b] >= 0 && req[b] < a.requests)
    a.put(req[b], dst[b] + blockIdx.y, src[b] + blockIdx.y);
}
__device__ void compress(Pool a, I req, int base, int old, I src, const float* ape, int pool,
                         unsigned char* page, int slot, bool round) {
  const int j = threadIdx.x;
  float peak = -CUDART_INF_F, acc = 0, denom = 0;
  for (int i = 0; i < pool; ++i) {
    const bool from_tail = i < old;
    const I row = from_tail ? req * a.tail + (base + i) % a.tail : src + i - old;
    float v = float((from_tail ? a.tk : a.k)[row * 128 + j]);
    float s = float((from_tail ? a.ts : a.s)[row * 128 + j]) + ape[i * 128 + j];
    float m = fmaxf(peak, s), rescale = __expf(peak - m), prob = __expf(s - m);
    acc = acc * rescale + v * prob;
    denom = denom * rescale + prob;
    peak = m;
  }
  float x = float(BF(acc / denom));
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    float other = __shfl_xor_sync(0xffffffff, x, d);
    x = j & d ? other - x : x + other;
  }
  __shared__ float scratch[128];
#pragma unroll
  for (int d = 32; d <= 64; d *= 2) {
    scratch[j] = x;
    __syncthreads();
    float other = scratch[j ^ d];
    __syncthreads();
    x = j & d ? other - x : x + other;
  }
  x = float(BF(x * 0.08838834764831845f));
  float m = fmaxf(fabsf(x), 1.e-4f);
  for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
  if (!(j % 32)) scratch[j / 32] = m;
  __syncthreads();
  m = fmaxf(fmaxf(scratch[0], scratch[1]), fmaxf(scratch[2], scratch[3]));
  __syncthreads();
  float scale = m * (1.f / 448.f);
  if (round) scale = exp2f(ceilf(log2f(scale)));
  reinterpret_cast<F8*>(page)[slot * 128 + j] = F8(x / scale);
  if (!j) reinterpret_cast<float*>(page + 64 * 128)[slot] = scale;
}
__global__ void assemble(Pool a, const I* req, const int* old, const I* src, const int* base,
                         const float* ape, int pool, unsigned char* buf, I pitch, I rows, const I* loc,
                         bool round) {
  I b = blockIdx.x, dest = loc[b];
  if (dest < 0 || dest / 64 >= rows || req[b] < 0 || req[b] >= a.requests) return;
  compress(a, req[b], base[b], old[b], src[b], ape, pool, buf + dest / 64 * pitch, dest % 64, round);
}
__global__ void decode_pool(Pool a, const I* req, const I* positions, const int* seq,
                            const I* cache, const int* pages, I cols, const float* ape, int pool,
                            unsigned char* buf, I pitch, I rows, bool round) {
  const I b = blockIdx.x, r = req[b], pos = positions[b];
  if (!cache[b] || r < 0 || r >= a.requests || pos < 0 || pos >= seq[b]) return;
  a.put(r, pos, b);
  if ((pos + 1) % pool) return;
  // Each thread reads only its own channel of the tail. As in plan(), a
  // compressed page spans pool consecutive physical token pages.
  const I id = pos / pool;
  const int page = pages[b * cols + min(id / 64 * pool, cols - 1)];
  if (page < 0 || page / pool >= rows) return;
  compress(a, r, pos + 1 - pool, pool, 0, ape, pool, buf + (page / pool) * pitch, id % 64, round);
}
__global__ void commit_pool(Pool a, const I* req, const int* start, const int* base, const I* loc,
                            const I* cache, const int* effective, const float* ape, int pool,
                            unsigned char* buf, I pitch, I rows, int width, int groups, bool round) {
  const I b = blockIdx.x, r = req[b];
  if (!cache[b * width] || r < 0 || r >= a.requests) return;
  const int pos = start[b];
  for (int j = 0; j < width; ++j) a.put(r, pos + j, b * width + j);
  __syncthreads();
  int n = (pos + (effective ? effective[b] : width)) / pool - pos / pool;
  for (int j = 0; j < min(n, groups); ++j) {
    I dest = loc[b * groups + j];
    if (dest >= 0 && dest / 64 < rows)
      compress(a, r, base[b] + j * pool, pool, 0, ape, pool, buf + dest / 64 * pitch, dest % 64, round);
  }
}
const native_shapes::Pool& pool_policy(int size) {
  const auto* policy = native_shapes::pool(size);
  TORCH_CHECK(policy && size > 0 && policy->page_tokens % size == 0, "Unsupported pooling factor ", size);
  return *policy;
}
Pool pool_data(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, int size) {
  const auto& policy = pool_policy(size);
  same_device(k, {&tk, &ts, &k, &s});
  TORCH_CHECK(tk.dim() == 3 && tk.size(2) == policy.head_dim && tk.sizes() == ts.sizes() && tk.size(1) > 0 &&
              k.size(1) == policy.head_dim && k.sizes() == s.sizes());
  return {bf(tk), bf(ts), bf(k), bf(s), tk.size(1), tk.size(0)};
}
unsigned char* pool_buffer(const Tensor& buf, int size) {
  const auto& policy = pool_policy(size);
  TORCH_CHECK(buf.dim() == 2 && buf.is_contiguous() && buf.size(1) >= policy.page_tokens * (policy.head_dim + 4) && buf.size(1) % 4 == 0);
  return buf.data_ptr<unsigned char>();
}
}  // namespace

void pool_layout(const Tensor& pages, const Tensor& offsets, const Tensor& sizes, const Tensor& starts,
                 const Tensor& lengths, const Tensor& pooled, const Tensor& concat, const Tensor& ks,
                 const Tensor& ke, int pool) {
  (void)pool_policy(pool);
  layout<<<sizes.numel(), 128, 0, stream(pages)>>>(
      pages.data_ptr<int>(), offsets.data_ptr<int>(), sizes.data_ptr<int>(), starts.data_ptr<int>(),
      lengths.data_ptr<int>(), pooled.data_ptr<int>(), concat.data_ptr<int>(), ks.data_ptr<int>(),
      ke.data_ptr<int>(), pages.size(1), pool);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pool_plan(const Tensor& start, const Tensor& req, const Tensor& pages, const Tensor& requests,
               const Tensor& ws, const Tensor& first, const Tensor& loc, const Tensor& lengths,
               const Tensor& pooled, int width, int pool) {
  (void)pool_policy(pool);
  plan<<<requests.numel(), 32, 0, stream(start)>>>(
      start.data_ptr<int>(), req.data_ptr<I>(), pages.data_ptr<int>(), requests.data_ptr<I>(),
      ws.data_ptr<int>(), first.data_ptr<int>(), loc.data_ptr<I>(), lengths.data_ptr<int>(),
      pooled.data_ptr<int>(), width, pool, pages.size(1), loc.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pool_gather(const Tensor& buf, const Tensor& pages, const Tensor& key, const Tensor& scale, int pool) {
  TORCH_CHECK(key.size(1) == pool_policy(pool).head_dim);
  gather_pool<<<key.size(0), 128, 0, stream(buf)>>>(pool_buffer(buf, pool), pages.data_ptr<int>(),
                                                    key.data_ptr<unsigned char>(), scale.data_ptr<float>(),
                                                    buf.size(1), buf.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pool_scatter(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, const Tensor& req,
                  const Tensor& dst, const Tensor& src, const Tensor& lengths, int pool) {
  scatter_pool<<<dim3(req.numel(), pool), 128, 0, stream(k)>>>(pool_data(tk, ts, k, s, pool), req.data_ptr<I>(),
                                                               dst.data_ptr<int>(), src.data_ptr<I>(),
                                                               lengths.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pool_extend(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, const Tensor& req,
                 const Tensor& old, const Tensor& src, const Tensor& base, const Tensor& ape,
                 const Tensor& buf, const Tensor& loc, bool round) {
  assemble<<<req.numel(), 128, 0, stream(k)>>>(pool_data(tk, ts, k, s, ape.size(0)), req.data_ptr<I>(),
                                               old.data_ptr<int>(), src.data_ptr<I>(), base.data_ptr<int>(),
                                               ape.data_ptr<float>(), ape.size(0), pool_buffer(buf, ape.size(0)),
                                               buf.size(1), buf.size(0), loc.data_ptr<I>(), round);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pool_decode(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s,
                 const Tensor& req, const Tensor& positions, const Tensor& seq, const Tensor& cache,
                 const Tensor& pages, const Tensor& ape, const Tensor& buf, bool round) {
  const auto n = req.numel();
  TORCH_CHECK(k.size(0) == n && positions.numel() == n && seq.numel() == n && cache.numel() == n &&
              pages.size(0) == n && pages.size(1) > 0 && pages.is_contiguous());
  decode_pool<<<n, 128, 0, stream(k)>>>(
      pool_data(tk, ts, k, s, ape.size(0)), req.data_ptr<I>(), positions.data_ptr<I>(), seq.data_ptr<int>(),
      cache.data_ptr<I>(), pages.data_ptr<int>(), pages.size(1), ape.data_ptr<float>(), ape.size(0),
      pool_buffer(buf, ape.size(0)), buf.size(1), buf.size(0), round);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pool_commit(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, const Tensor& req,
                 const Tensor& start, const Tensor& base, const Tensor& loc, const Tensor& cache,
                 const Tensor& effective, const Tensor& ape, const Tensor& buf, int width, bool round) {
  commit_pool<<<req.numel(), 128, 0, stream(k)>>>(
      pool_data(tk, ts, k, s, ape.size(0)), req.data_ptr<I>(), start.data_ptr<int>(), base.data_ptr<int>(),
      loc.data_ptr<I>(), cache.data_ptr<I>(), effective.defined() ? effective.data_ptr<int>() : nullptr,
      ape.data_ptr<float>(), ape.size(0), pool_buffer(buf, ape.size(0)), buf.size(1), buf.size(0), width, loc.size(1),
      round);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// Use the same FP32 reduction tree in verification and accepted-token
// replay. Otherwise a rejected draft can change subsequent state.
__device__ __forceinline__ float kda_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
// Match the reference recurrent kernel's four adjacent elements per lane.
// Each pair has one rounded product and one multiply-add.
__device__ __forceinline__ float kda_dot4(const float* a, const float* b) {
  return fmaf(a[0], b[0], __fmul_rn(a[1], b[1])) + fmaf(a[2], b[2], __fmul_rn(a[3], b[3]));
}

template<int N>
__device__ __forceinline__ float kda_dot(const float (&a)[N], const float (&b)[N]) {
  static_assert(N == 2 || N == 4 || N == 8);
  if constexpr (N == 2) return fmaf(a[0], b[0], __fmul_rn(a[1], b[1]));
  else if constexpr (N == 4) return kda_dot4(a, b);
  else return kda_dot4(a, b) + kda_dot4(a + 4, b + 4);
}

template<int N>
__device__ __forceinline__ float kda_inv_norm(const float (&x)[N]) {
  return __fdividef(1.f, approx_sqrt(kda_sum(kda_dot(x, x)) + 1.e-6f));
}

__device__ __forceinline__ float kda_gate(bool bounded, float lower, float scale, float a) {
  if (bounded) return lower * __fdividef(1.f, 1.f + __expf(-scale * a));
  return -scale * (a > 20.f ? a : log1pf(__expf(a)));
}

// Each warp updates a single value row of the [V,K] state. Store a
// checkpoint immediately after its selected step, before applying the rest.
template<int D>
__global__ void replay_state(float* state, const BF* v, const BF* k, const float* g, const float* beta,
                             const int* slots, const int* lengths, const I* tracks, const I* steps,
                             I capacity, I requests, int heads, int groups, int window, int values) {
  constexpr int N = D / 32;
  const int lane = threadIdx.x % 32, j = blockIdx.x * 8 + threadIdx.x / 32;
  const I b = blockIdx.y, layer = blockIdx.z / heads, h = blockIdx.z % heads, slot = slots[b];
  const int n = lengths[b];
  if (slot <= 0 || slot >= capacity || n <= 0 || j >= values) return;
  const I base = ((layer * capacity + slot) * heads + h) * values + j;
  const I vi = ((layer * requests + b) * heads + h) * window;
  const I ki = ((layer * requests + b) * groups + h * groups / heads) * window;
  float s[N];
#pragma unroll
  for (int i = 0; i < N; ++i) s[i] = state[base * D + lane * N + i];
  for (int t = 0; t < min(n, window); ++t) {
    float x[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
      x[i] = float(k[(ki + t) * D + lane * N + i]);
      s[i] *= __expf(g[(vi + t) * D + lane * N + i]);
    }
    const float inv = kda_inv_norm(x);
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] *= inv;
    float d = (float(v[(vi + t) * values + j]) - kda_sum(kda_dot(x, s))) * beta[vi + t];
#pragma unroll
    for (int i = 0; i < N; ++i) s[i] = fmaf(x[i], d, s[i]);
    if (tracks && steps[b] == t && tracks[b] > 0 && tracks[b] < capacity) {
      I track = base + (tracks[b] - slot) * heads * values;
#pragma unroll
      for (int i = 0; i < N; ++i) state[track * D + lane * N + i] = s[i];
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i) state[base * D + lane * N + i] = s[i];
}
struct Windows {
  const BF* src;
  BF* dst;
  I src_layer, src_req, src_step, src_ch, src_win, dst_layer, dst_req;
  int reqs, steps, slots, channels, width;
};
__global__ void scatter_windows(Windows w, Indices ids, Indices steps, Indices tracks, Indices checkpoints,
                                int n) {
  const int row = blockIdx.x, b = row < n ? row : row - n;
  const I slot = row < n ? ids[b] : tracks[b], t = row < n ? steps[b] : checkpoints[b];
  if (slot < 0 || slot >= w.slots || b >= w.reqs || t < 0 || t >= w.steps) return;
  const I source = blockIdx.y * w.src_layer + b * w.src_req + t * w.src_step;
  const I target = blockIdx.y * w.dst_layer + slot * w.dst_req;
  for (int j = blockIdx.z * 256 + threadIdx.x; j < w.channels * w.width; j += gridDim.z * 256)
    w.dst[target + j] = w.src[source + j / w.width * w.src_ch + j % w.width * w.src_win];
}
}  // namespace

void kda_fold(const Tensor& state, const Tensor& v, const Tensor& k, const Tensor& gate, const Tensor& beta,
              const Tensor& slots, const Tensor& lengths, const Tensor& tracks, const Tensor& steps) {
  const c10::cuda::CUDAGuard guard(state.device());
  same_device(state, {&state, &v, &k, &gate, &beta, &slots, &lengths});
  if (tracks.defined()) same_device(state, {&tracks, &steps});
  const auto n = slots.numel(), l = state.size(0), h = state.size(2), values = state.size(3);
  const auto requests = v.size(1), groups = k.size(2), window = v.size(-2);
  TORCH_CHECK(native_shapes::kda(state.size(4), h), "Unsupported native KDA replay layout");
  TORCH_CHECK(groups > 0 && h % groups == 0 && n <= requests && lengths.numel() >= n &&
              v.numel() == l * requests * h * window * values &&
              k.numel() == l * requests * groups * window * state.size(4) &&
              gate.numel() == l * requests * h * window * state.size(4) && beta.numel() == l * requests * h * window &&
              (!tracks.defined() || (tracks.numel() >= n && steps.numel() >= n)));
  if (!n) return;
  native_shapes::dispatch_kda(state.size(4), [&]<int D>() {
    replay_state<D><<<dim3((values + 7) / 8, n, h * l), 256, 0, stream(state)>>>(
        state.data_ptr<float>(), bf(v), bf(k), gate.data_ptr<float>(), beta.data_ptr<float>(),
        slots.data_ptr<int>(), lengths.data_ptr<int>(), tracks.defined() ? tracks.data_ptr<I>() : nullptr,
        steps.defined() ? steps.data_ptr<I>() : nullptr, state.size(1), requests, h, groups, window, values);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void conv_scatter(const Tensor& src, const Tensor& dst, const Tensor& ids, const Tensor& steps,
                  const Tensor& tracks, const Tensor& checkpoints, int n, int m) {
  const c10::cuda::CUDAGuard guard(dst.device());
  same_device(dst, {&dst, &ids, &steps, &tracks, &checkpoints});
  TORCH_CHECK(src.device() == dst.device() && src.dim() == 5 && dst.dim() == 4 &&
              src.size(0) == dst.size(0) && src.size(3) == dst.size(2) && src.size(4) == dst.size(3) &&
              ids.numel() >= n && steps.numel() >= n && tracks.numel() >= m && checkpoints.numel() >= m);
  Windows w{bf(src),          bf(dst),          src.stride(0),    src.stride(1),   src.stride(2),
            src.stride(3),    src.stride(4),    dst.stride(0),    dst.stride(1),   int(src.size(1)),
            int(src.size(2)), int(dst.size(1)), int(dst.size(2)), int(dst.size(3))};
  if (n + m == 0) return;
  scatter_windows<<<dim3(n + m, dst.size(0), (w.channels * w.width + 1023) / 1024), 256, 0, stream(dst)>>>(
      w, Indices(ids), Indices(steps), Indices(tracks), Indices(checkpoints), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// DSpark only consumes the compact window. Derive indices directly from
// the request and its valid suffix to avoid an offsets allocation.
__global__ void window_ids(const int* lens, const I* requests, const I* valid, const int* table, const I* map,
                           const I* loc, int* output, int* lengths, int block, int window, int width, I pitch,
                           I rows, I capacity, I slots) {
  const I t = blockIdx.x, first = t / block * block, req = requests[first];
  const I prefix = I(lens[first]) - 1;
  int n = 0;
  if (req >= 0 && req < rows && req < slots && prefix > 0 && prefix <= pitch) {
    I avail = prefix - valid[req];
    if (avail > 0)
      n = int(prefix < avail ? (prefix < window ? prefix : window) : (avail < window ? avail : window));
  }
  if (!threadIdx.x) lengths[t] = n + block;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    I full = j < n ? table[req * pitch + prefix - n + j] : j < n + block ? loc[first + j - n] : -1;
    output[t * width + j] = full >= 0 && full < capacity ? int(map[full]) : -1;
  }
}
struct RotaryTable {
  const float* fp;
  const BF* bf16;
  I pitch, rows;
  __device__ float get(I pos, int col) const {
    if (pos < 0 || pos >= rows) return 0.f;
    return fp ? fp[pos * pitch + col] : float(bf16[pos * pitch + col]);
  }
};
RotaryTable rotary(const Tensor& t, int d) {
  TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 && t.size(1) >= d);
  bool fp = t.scalar_type() == at::kFloat;
  return {fp ? t.data_ptr<float>() : nullptr, fp ? nullptr : bf(t), t.stride(0), t.size(0)};
}
__global__ void qk_rope(BF* qkv, const BF* q, const BF* k, RotaryTable table, const I* pos, const I* axes,
                        I pitch, I plane, int heads, int d, float eps, bool match) {
  const int lane = threadIdx.x;
  auto row = qkv + I(blockIdx.x) * pitch + blockIdx.y * d;
  auto w = blockIdx.y < heads ? q : k;
  float ss = 0;
  for (int i = 0; i < d / 32; ++i) {
    float v = float(row[lane * (d / 32) + i]);
    ss = fmaf(v, v, ss);
  }
  for (int step = 16; step; step /= 2) ss += __shfl_xor_sync(0xffffffff, ss, step);
  float inv = match ? rsqrtf(fmaf(ss, 1.f / d, eps)) : 1.f / sqrtf(ss / d + eps);
  for (int j = lane; j < d / 2; j += 32) {
    I p = pos[blockIdx.x + (axes ? axes[j] * plane : 0)];
    float c = table.get(p, j), s = table.get(p, j + d / 2);
    float a = float(BF(float(row[j]) * inv * float(w[j])));
    float b = float(BF(float(row[j + d / 2]) * inv * float(w[j + d / 2])));
    if (table.fp) {
      row[j] = BF(fmaf(a, c, -__fmul_rn(b, s)));
      row[j + d / 2] = BF(fmaf(b, c, __fmul_rn(a, s)));
    } else {
      row[j] = BF(float(BF(a * c)) - float(BF(b * s)));
      row[j + d / 2] = BF(float(BF(b * c)) + float(BF(a * s)));
    }
  }
}

struct HeadView {
  BF* data;
  I layer, token, head;
};
__global__ void stacked(const BF* kv, const BF* norm, const float* eps, RotaryTable table, const I* pos,
                        HeadView k, HeadView v, I pitch, I layer_stride, I gain_stride, int d, int rot) {
  const I t = blockIdx.x, h = blockIdx.y, l = blockIdx.z;
  const BF* src = kv + t * pitch + l * layer_stride + h * d;
  BF* ko = k.data + l * k.layer + t * k.token + h * k.head;
  BF* vo = v.data + l * v.layer + t * v.token + h * v.head;
  norm += l * gain_stride;
  float ss = 0;
  for (int j = threadIdx.x; j < d; j += 32) {
    float x = float(src[j]);
    ss = fmaf(x, x, ss);
    vo[j] = src[gridDim.y * d + j];
  }
  float inv = rsqrtf(warp_sum(ss) / d + eps[l]);
  for (int j = threadIdx.x; j < rot / 2; j += 32) {
    float a = float(src[j]) * inv * float(norm[j]);
    float b = float(src[j + rot / 2]) * inv * float(norm[j + rot / 2]);
    float c = table.get(pos[t], j), s = table.get(pos[t], j + rot / 2);
    ko[j] = BF(a * c - b * s);
    ko[j + rot / 2] = BF(b * c + a * s);
  }
  for (int j = rot + threadIdx.x; j < d; j += 32) ko[j] = BF(float(src[j]) * inv * float(norm[j]));
}
}  // namespace

void dspark_window(const Tensor& lens, const Tensor& requests, const Tensor& valid, const Tensor& table,
                   const Tensor& map, const Tensor& loc, const Tensor& output, const Tensor& lengths,
                   int block, int window) {
  const c10::cuda::CUDAGuard guard(table.device());
  TORCH_CHECK(requests.numel() >= lens.numel() && loc.numel() >= lens.numel());
  if (!lens.numel()) return;
  window_ids<<<lens.numel(), 256, 0, stream(table)>>>(
      lens.data_ptr<int>(), requests.data_ptr<I>(), valid.data_ptr<I>(), table.data_ptr<int>(),
      map.data_ptr<I>(), loc.data_ptr<I>(), output.data_ptr<int>(), lengths.data_ptr<int>(), block, window,
      output.size(1), table.stride(0), table.size(0), map.numel(), valid.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void table_rope(const Tensor& qkv, const Tensor& q, const Tensor& k, const Tensor& table, const Tensor& pos,
                const Tensor& axes, int nq, int nk, int dim, float eps, bool match) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(dim % 32 == 0 && qkv.stride(1) == 1 && qkv.size(1) >= (nq + nk) * dim && q.numel() >= dim &&
              k.numel() >= dim && q.is_contiguous() && k.is_contiguous() && pos.stride(-1) == 1 &&
              pos.size(-1) >= qkv.size(0) && (!axes.defined() || axes.numel() >= dim / 2));
  if (!qkv.size(0)) return;
  qk_rope<<<dim3(qkv.size(0), nq + nk), 32, 0, stream(qkv)>>>(
      bf(qkv), bf(q), bf(k), rotary(table, dim), pos.data_ptr<I>(),
      axes.defined() ? axes.data_ptr<I>() : nullptr, qkv.stride(0), pos.stride(0), nq, dim, eps, match);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void stacked_rope(const Tensor& kv, const Tensor& norm, const Tensor& eps, const Tensor& table,
                  const Tensor& pos, const Tensor& k, const Tensor& v, int rot) {
  const c10::cuda::CUDAGuard guard(kv.device());
  TORCH_CHECK(kv.stride(2) == 1 && norm.stride(1) == 1 && eps.is_contiguous() && pos.is_contiguous() &&
              pos.numel() >= kv.size(0) && k.stride(3) == 1 && v.stride(3) == 1);
  auto view = [](const Tensor& x) { return HeadView{bf(x), x.stride(0), x.stride(1), x.stride(2)}; };
  if (!kv.size(0)) return;
  stacked<<<dim3(kv.size(0), k.size(2), k.size(0)), 32, 0, stream(kv)>>>(
      bf(kv), bf(norm), eps.data_ptr<float>(), rotary(table, rot), pos.data_ptr<I>(), view(k), view(v),
      kv.stride(0), kv.stride(1), norm.stride(0), k.size(3), rot);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
struct StateStep {
  const BF *q, *key, *v, *a, *beta;
  const float *al, *dt;
  float *state, *snapshots, *track;
  BF *out, *raw_v, *raw_k;
  float *gates, *betas;
  const int* offsets;
  const I* checkpoint;
  I sq, sk, sv, sa, sb, capacity, scratch;
  int heads, values, steps, tokens;
  float lower;
  bool bounded, verify;
};
#include "native_kda_tile.cuh"

// Normalize each query/key and evaluate the gate once per head and token.
// During verification, save the original key, value and gate in the replay
// ring here so the recurrence only needs to read the packed coefficients.
template <bool Verify>
__global__ void prepare_recurrence(StateStep p, Indices rings, int sequences, float* packed) {
  int h = blockIdx.y, t = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= p.tokens) return;
  I dest_ring = -1;
  if constexpr (Verify) {
    // Locate the sequence by the end offsets. Empty sequences and graph
    // padding have no replay entry. Do not copy offsets back to the CPU.
    int lo = 0, hi = sequences;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (p.offsets[mid + 1] <= t) lo = mid + 1;
      else hi = mid;
    }
    if (lo == sequences) return;
    const int first = p.offsets[lo], last = p.offsets[lo + 1];
    // Match the recurrent kernel before computing a step or writing scratch.
    if (first < 0 || first > t || last <= t || last > p.tokens) return;
    const I ring = rings[lo];
    const int step = t - first;
    if (ring >= 0 && ring < p.scratch && step < p.steps)
      dest_ring = (ring * p.heads + h) * p.steps + step;
    if (dest_ring >= 0 && !lane)
      p.betas[dest_ring] = __fdividef(1.f, 1.f + __expf(-float(p.beta[t * p.sb + h])));
  }
  I dest = (I(h) * p.tokens + t) * 384;
  float q[4], k[4];
  float scale = __expf(p.al[h]);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int col = lane * 4 + i, c = h * 128 + col;
    q[i] = float(p.q[t * p.sq + c]);
    k[i] = float(p.key[t * p.sk + c]);
    float a = float(p.a[t * p.sa + c]) + p.dt[c];
    float g = kda_gate(p.bounded, p.lower, scale, a);
    packed[dest + 256 + lane * 4 + i] = __expf(g);
    if constexpr (Verify) {
      if (dest_ring >= 0) {
        p.raw_k[dest_ring * 128 + col] = p.key[t * p.sk + c];
        p.raw_v[dest_ring * 128 + col] = p.v[t * p.sv + c];
        p.gates[dest_ring * 128 + col] = g;
      }
    }
  }
  float qi = kda_inv_norm(q);
  float ki = kda_inv_norm(k);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    packed[dest + lane * 4 + i] = q[i] * qi * 0.08838834764831845f;
    packed[dest + 128 + lane * 4 + i] = k[i] * ki;
  }
}
template <int V, bool Verify, int Unroll, bool VectorState = false>
__global__ void prompt_recurrence(StateStep p, Indices slots, const float* __restrict__ packed) {
  static_assert(V % 4 == 0);
  int h = blockIdx.z, b = blockIdx.y, lane = threadIdx.x % 32;
  int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * V;
  int first = p.offsets[b], last = p.offsets[b + 1];
  if (first < 0 || first >= last || last > p.tokens) return;
  I slot = slots[b], base = ((slot * p.heads + h) * 128 + row) * 128 + lane * 4;
  const bool live = slot > 0 && slot < p.capacity;
  float state[V][4];
#pragma unroll
  for (int j = 0; j < V; ++j) {
    if constexpr (VectorState) {
      // The row pitch is 128 floats and each lane owns four consecutive keys.
      const float4 v = live ? *reinterpret_cast<const float4*>(p.state + base + j * 128) : float4{};
      state[j][0] = v.x;
      state[j][1] = v.y;
      state[j][2] = v.z;
      state[j][3] = v.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) state[j][i] = live ? p.state[base + j * 128 + i] : 0.f;
    }
  }
  const BF* __restrict__ val = p.v;
  const BF* __restrict__ rate = p.beta;
  // Overlap the next token's loads with this token's warp reductions.
#pragma unroll Unroll
  for (int t = first; t < last; ++t) {
    const float* ptr = packed + (I(h) * p.tokens + t) * 384 + lane * 4;
    const auto q = *reinterpret_cast<const float4*>(ptr);
    const auto k = *reinterpret_cast<const float4*>(ptr + 128);
    const auto g = *reinterpret_cast<const float4*>(ptr + 256);
    const float qv[4] = {q.x, q.y, q.z, q.w}, kv[4] = {k.x, k.y, k.z, k.w}, gv[4] = {g.x, g.y, g.z, g.w};
    const float beta = __fdividef(1.f, 1.f + __expf(-float(rate[t * p.sb + h])));
    float predictions[V];
    struct alignas(sizeof(BF) * V) Block { BF data[V]; };
    Block values = *reinterpret_cast<const Block*>(val + t * p.sv + h * 128 + row);

#pragma unroll
    for (int j = 0; j < V; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        state[j][i] *= gv[i];
      }
      predictions[j] = kda_dot4(kv, state[j]);
    }
    float result[V];
#pragma unroll
    for (int j = 0; j < V; j += 4) {
      // Reduce four value rows together. The high two lane bits select
      // the result row after the first two XOR exchanges. Subsequent
      // exchanges preserve that row and the scalar reduction order.
      auto fold = [lane](float x, float y, int d) {
        float mine = lane & d ? y : x;
        float other = lane & d ? x : y;
        return mine + __shfl_xor_sync(0xffffffff, other, d);
      };
      auto reduce = [&](float* a) {
        float sum = fold(fold(a[0], a[2], 16), fold(a[1], a[3], 16), 8);
#pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
        return sum;
      };
      float packed_pred = reduce(predictions + j);
#pragma unroll
      for (int r = j; r < j + 4; ++r) {
        float update = (float(values.data[r]) - __shfl_sync(0xffffffff, packed_pred, (r - j) * 8)) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          state[r][i] = fmaf(kv[i], update, state[r][i]);
        }
        result[r] = kda_dot4(qv, state[r]);
      }
      float packed_out = reduce(result + j);
      if (!(lane & 7)) p.out[(I(t) * p.heads + h) * 128 + row + j + lane / 8] = BF(packed_out);
    }
  }
  if (live && !Verify) {
#pragma unroll
    for (int j = 0; j < V; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) p.state[base + j * 128 + i] = state[j][i];
    }
  }
}

template<int D>
__global__ void recurrence(StateStep p, Indices slots, Indices rings) {
  constexpr int N = D / 32;
  const int lane = threadIdx.x % 32, j = blockIdx.x * 4 + threadIdx.x / 32, b = blockIdx.y, h = blockIdx.z;
  if (j >= p.values) return;
  const I slot = slots[b], ring = p.verify ? rings[b] : 0;
  const int first = p.offsets ? p.offsets[b] : b, end = p.offsets ? p.offsets[b + 1] : b + 1;
  if (first < 0 || first >= end || end > p.tokens) return;
  const bool live = slot > 0 && slot < p.capacity;
  const bool save = p.verify && ring >= 0 && ring < p.scratch;
  const I state_offset = ((slot * p.heads + h) * p.values + j) * D;
  const float scale = __expf(p.al[h]);
  float s[N];
#pragma unroll
  for (int i = 0; i < N; ++i) s[i] = live ? p.state[state_offset + lane * N + i] : 0;
  for (int t = first; t < end; ++t) {
    const int step = t - first;
    const bool record = save && step < p.steps;
    const I dest = (ring * p.heads + h) * p.steps + step;
    const float beta = __fdividef(1.f, 1.f + __expf(-float(p.beta[t * p.sb + h])));
    BF val = p.v[t * p.sv + h * p.values + j];
    if (record && p.raw_v && !lane) {
      p.raw_v[dest * p.values + j] = val;
      if (!j) p.betas[dest] = beta;
    }
    float q[N], k[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const int col = lane * N + i, c = h * D + col;
      float a = float(p.a[t * p.sa + c]) + p.dt[c];
      float g = kda_gate(p.bounded, p.lower, scale, a);
      BF key = p.key[t * p.sk + c];
      q[i] = float(p.q[t * p.sq + c]);
      k[i] = float(key);
      if (record && p.raw_k && !j) {
        p.raw_k[dest * D + col] = key;
        p.gates[dest * D + col] = g;
      }
      if (p.checkpoint && step == p.checkpoint[b] * 64)
        p.track[((I(b) * p.heads + h) * p.values + j) * D + col] = s[i];
      s[i] *= __expf(g);
    }
    const float qi = kda_inv_norm(q), ki = kda_inv_norm(k);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      k[i] *= ki;
      q[i] = q[i] * qi * (D == 128 ? 0.08838834764831845f : D == 64 ? 0.125f : 0.0625f);
    }
    const float update = (float(val) - kda_sum(kda_dot(k, s))) * beta;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      s[i] = fmaf(k[i], update, s[i]);
      if (record && p.snapshots)
        p.snapshots[(((ring * p.steps + step) * p.heads + h) * p.values + j) * D + lane * N + i] = s[i];
    }
    const float o = kda_sum(kda_dot(q, s));
    if (!lane) p.out[(I(t) * p.heads + h) * p.values + j] = BF(o);
  }
  if (!p.verify && live) {
#pragma unroll
    for (int i = 0; i < N; ++i) p.state[state_offset + lane * N + i] = s[i];
  }
}

struct ConvArgs {
  const BF* input;
  const BF* weight;
  BF* output;
  BF* state;
  BF* windows;
  I ss, sc, sw, wr, wt, wc, ww, xr, fr, fc, capacity, scratch;
  int width, channels, steps;
  const float* fp;
};
template<int Width>
__global__ void causal(ConvArgs p, Indices slots, Indices rings) {
  const I b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= p.channels) return;
  const I slot = slots[b], ring = p.windows ? rings[b] : 0;
  if (slot < 0 || slot >= p.capacity) return;
  BF* state = p.state + slot * p.ss + c * p.sc;
  float history[4];
  for (int i = 0; i < Width - 1; ++i) history[i] = float(state[i * p.sw]);
  float coeff[Width];
#pragma unroll
  for (int j = 0; j < Width; ++j)
    coeff[j] = p.fp ? p.fp[c * p.fr + j * p.fc] : float(p.weight[c * p.fr + j * p.fc]);
#pragma unroll 4
  for (int t = 0; t < p.steps; ++t) {
    const I r = b * p.steps + t;
    history[Width - 1] = float(p.input[r * p.xr + c]);
    float output = 0;
    for (int i = 0; i < Width; ++i)
      output = fmaf(history[i], coeff[i], output);
    p.output[r * p.channels + c] = BF(__fdividef(output, 1.f + __expf(-output)));
    for (int i = 0; i < Width - 1; ++i) {
      history[i] = history[i + 1];
      if (p.windows && ring >= 0 && ring < p.scratch)
        p.windows[ring * p.wr + t * p.wt + c * p.wc + i * p.ww] = BF(history[i]);
    }
  }
  // The verification path above records every speculative window.
  // Ordinary decode commits only the final history for the sequence.
  if (!p.windows) {
#pragma unroll
    for (int i = 0; i < Width - 1; ++i) state[i * p.sw] = BF(history[i]);
  }
}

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

void kda(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a, const Tensor& b,
         const Tensor& al, const Tensor& dt, const Tensor& state, const Tensor& slots, const Tensor& offsets,
         const Tensor& out, bool bounded, float lower, const Tensor& scratch, const Tensor& snapshots,
         const Tensor& rv, const Tensor& rk, const Tensor& gate, const Tensor& beta, const Tensor& track,
         const Tensor& checkpoint) {
  const c10::cuda::CUDAGuard guard(q.device());
  int heads = q.size(2), values = v.size(3), n = slots.numel();
  const auto* policy = native_shapes::kda(q.size(3), heads);
  TORCH_CHECK(policy, "No native KDA specialization for ", heads, " heads of width ", q.size(3));
  TORCH_CHECK(q.stride(2) == q.size(3) && k.stride(2) == q.size(3) && v.stride(2) == values &&
              a.stride(1) == 1 && b.stride(1) == 1 && slots.is_contiguous() && out.is_contiguous() &&
              out.numel() == v.numel() && al.is_contiguous() && dt.is_contiguous() &&
              (offsets.defined() ? offsets.numel() >= n + 1 && offsets.is_contiguous() : q.size(1) == n));
  if (scratch.defined()) TORCH_CHECK(scratch.numel() >= n && scratch.is_contiguous());
  if (track.defined())
    TORCH_CHECK(checkpoint.defined() && checkpoint.numel() >= n &&
                track.numel() == I(n) * heads * values * q.size(3) && track.is_contiguous());
  if (rv.defined()) {
    same_device(q, {&rv, &rk, &gate, &beta});
    TORCH_CHECK(rv.size(1) == heads && rv.size(-1) == values && rk.size(1) == heads && rk.size(-1) == q.size(3) &&
                rk.numel() == gate.numel() && rv.numel() == beta.numel() * values &&
                rk.numel() == beta.numel() * q.size(3));
  }
  const int steps = rv.defined() ? rv.size(-2) : snapshots.defined() ? snapshots.size(1) : 0;
  const I rows = rv.defined() ? rv.size(0) : snapshots.defined() ? snapshots.size(0) : 0;
  StateStep p{bf(q),
              bf(k),
              bf(v),
              bf(a),
              bf(b),
              al.data_ptr<float>(),
              dt.data_ptr<float>(),
              state.data_ptr<float>(),
              snapshots.defined() ? snapshots.data_ptr<float>() : nullptr,
              track.defined() ? track.data_ptr<float>() : nullptr,
              bf(out),
              rv.defined() ? bf(rv) : nullptr,
              rk.defined() ? bf(rk) : nullptr,
              gate.defined() ? gate.data_ptr<float>() : nullptr,
              beta.defined() ? beta.data_ptr<float>() : nullptr,
              offsets.defined() ? offsets.data_ptr<int>() : nullptr,
              checkpoint.defined() ? checkpoint.data_ptr<I>() : nullptr,
              q.stride(1),
              k.stride(1),
              v.stride(1),
              a.stride(0),
              b.stride(0),
              state.size(0),
              rows,
              heads,
              values,
              steps,
              int(q.size(1)),
              lower,
              bounded,
              scratch.defined()};
  if (!n) return;
  // Chunked KDA uses the bounded gate. Keep the scalar
  // recurrence for checkpoints, small batches, and other gate types.
  const bool tile = q.size(3) == 128 && values == 128;
  if (tile && !p.verify && !p.checkpoint && p.offsets && bounded && lower >= -5.f && lower <= 0.f &&
      p.tokens >= I(policy->chunk_tokens) * n && p.tokens <= policy->max_tokens && aligned8(out)) {
    native_shapes::dispatch_kda_chunk(policy->chunk_tokens, [&]<int Tokens>() {
      const auto pitch = (p.tokens + (Tokens - 1)) / Tokens + n - 1;
      auto buffer = at::empty({I(heads) * pitch * I(sizeof(kda_chunk::Chunk))}, q.options().dtype(at::kByte));
      auto* chunks = reinterpret_cast<kda_chunk::Chunk*>(buffer.data_ptr<uint8_t>());
      constexpr auto bytes = sizeof(kda_chunk::Scratch);
      C10_CUDA_CHECK(cudaFuncSetAttribute(kda_chunk::prepare<Tokens>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      kda_chunk::prepare<Tokens><<<dim3(pitch, heads), 512, bytes, stream(q)>>>(p, chunks, n);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      kda_chunk::run<Tokens><<<dim3(16, heads, n), 32, 0, stream(q)>>>(p, Indices(slots), chunks);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return;
  }
  const bool replay = p.verify && p.raw_v && !p.snapshots;
  if (tile && (!p.verify || replay) && !p.checkpoint && p.offsets &&
      p.tokens >= policy->min_packed_tokens && p.tokens <= policy->max_tokens && aligned8(v) && p.sv % 8 == 0) {
    auto workspace = at::empty({heads, p.tokens, 384}, q.options().dtype(at::kFloat));
    auto* packed = workspace.data_ptr<float>();
    const dim3 grid((p.tokens + 3) / 4, heads);
    // Reuse coefficients across eight value rows. Use a short loop for
    // verification and pipeline token loads for prefill.
    if (replay) {
      prepare_recurrence<true><<<grid, 128, 0, stream(q)>>>(p, Indices(scratch), n, packed);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      // Pipeline the next draft's loads with the current warp reductions.
      // Contiguous views can still have an unaligned storage offset.
      auto verify = aligned8(state) ? prompt_recurrence<8, true, 2, true> : prompt_recurrence<8, true, 1>;
      verify<<<dim3(16, n, heads), 32, 0, stream(q)>>>(p, Indices(slots), packed);
    } else {
      prepare_recurrence<false><<<grid, 128, 0, stream(q)>>>(p, Indices(slots), n, packed);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      prompt_recurrence<8, false, 5><<<dim3(16, n, heads), 32, 0, stream(q)>>>(p, Indices(slots), packed);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  native_shapes::dispatch_kda(q.size(3), [&]<int D>() {
    recurrence<D><<<dim3((values + 3) / 4, n, heads), 128, 0, stream(q)>>>(
        p, Indices(slots), Indices(scratch.defined() ? scratch : slots));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// A graph replay can change both the active rows and their checkpoint slots.
// Address each packed [layer, slot] with 64-bit offsets, regardless of dtype.
__global__ void track_rows(unsigned char* conv, unsigned char* ssm, Indices slots, const bool* mask,
                           const I* targets, I batch, I capacity, I conv_bytes, I ssm_bytes) {
  const I b = blockIdx.y % batch;
  if (!mask[b]) return;
  const I src = slots[b], dst = targets[b];
  if (src < 0 || src >= capacity || dst < 0 || dst >= capacity || src == dst) return;
  const I layer = blockIdx.y / batch;
  const bool temporal = blockIdx.x & 1;
  const I bytes = temporal ? ssm_bytes : conv_bytes;
  auto* base = (temporal ? ssm : conv) + layer * capacity * bytes;
  const I start = (blockIdx.x / 2) * blockDim.x + threadIdx.x;
  const I step = (gridDim.x / 2) * blockDim.x;
  if (bytes % sizeof(uint4) == 0) {
    auto* words = reinterpret_cast<uint4*>(base);
    const I n = bytes / sizeof(uint4);
    for (I j = start; j < n; j += step) words[dst*n+j] = words[src*n+j];
  } else {
    for (I j = start; j < bytes; j += step) base[dst*bytes+j] = base[src*bytes+j];
  }
}
}  // namespace

void track_mamba(const Tensor& conv, const Tensor& ssm, const Tensor& slots, const Tensor& mask,
                 const Tensor& targets, std::int64_t batch) {
  const c10::cuda::CUDAGuard guard(conv.device());
  same_device(conv, {&ssm, &slots, &mask, &targets});
  const I layers = conv.size(0), capacity = conv.size(1);
  TORCH_CHECK(batch > 0 && layers > 0 && capacity > 0 && layers * batch <= 65535 &&
              ssm.size(0) == layers && ssm.size(1) == capacity && conv.is_contiguous() &&
              ssm.is_contiguous() && slots.numel() >= batch && mask.numel() >= batch &&
              targets.numel() >= batch);
  const I a = conv.nbytes() / (layers * capacity), b = ssm.nbytes() / (layers * capacity);
  const I blocks = std::clamp<I>((std::max(a, b) + 32767) / 32768, 1, 128);
  track_rows<<<dim3(2 * blocks, layers * batch), 256, 0, stream(conv)>>>(
      static_cast<unsigned char*>(conv.data_ptr()), static_cast<unsigned char*>(ssm.data_ptr()),
      Indices(slots), mask.data_ptr<bool>(), targets.data_ptr<I>(), batch, capacity, a, b);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kda_conv(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& slots,
              const Tensor& windows, const Tensor& scratch, const Tensor& out, int steps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.stride(1) == 1 && out.is_contiguous() && out.numel() == x.numel() && steps > 0 &&
              x.size(0) % steps == 0 && slots.numel() >= x.size(0) / steps && state.size(1) == x.size(1) &&
              state.size(2) == w.size(1) - 1 && w.size(0) == x.size(1) && w.size(1) >= 2 && w.size(1) <= 4);
  bool verify = windows.defined();
  if (verify)
    TORCH_CHECK(windows.size(1) >= steps && windows.size(2) == x.size(1) &&
                windows.size(3) >= state.size(2) && scratch.numel() >= x.size(0) / steps);
  ConvArgs p{bf(x),
             w.scalar_type() == at::kFloat ? nullptr : bf(w),
             bf(out),
             bf(state),
             verify ? bf(windows) : nullptr,
             state.stride(0),
             state.stride(1),
             state.stride(2),
             verify ? windows.stride(0) : 0,
             verify ? windows.stride(1) : 0,
             verify ? windows.stride(2) : 0,
             verify ? windows.stride(3) : 0,
             x.stride(0),
             w.stride(0),
             w.stride(1),
             state.size(0),
             verify ? windows.size(0) : 0,
             int(w.size(1)),
             int(x.size(1)),
             steps,
             w.scalar_type() == at::kFloat ? w.data_ptr<float>() : nullptr};
  if (!x.size(0)) return;
  auto kernel = p.width == 4 ? causal<4> : p.width == 3 ? causal<3> : causal<2>;
  kernel<<<dim3(x.size(0) / steps, (x.size(1) + 255) / 256), 256, 0, stream(x)>>>(
      p, Indices(slots), Indices(verify ? scratch : slots));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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

namespace {
// Verify-mode sequence scans and physical-page metadata. Grid bounds
// stay fixed under graph replay, while lengths live on the device.
__global__ void pooled_tables(const int* seq, const I* requests, const int* table, int* full, int* cu,
                              int* pages, int* expanded, int* dsa, int* sum, int* real, int batch, int n,
                              int width, int pool, int topk, int splits, I stride, I req_stride, I pitch,
                              I page_stride, I real_stride, I max_request, bool verify) {
  if (!blockIdx.x) {
    if (threadIdx.x) return;
    cu[0] = sum[0] = 0;
    int a = 0, b = 0;
    for (int i = 0; i < batch; ++i) {
      // Verify supplies the prefix length. Decode already includes its one token.
      int base = seq[i * stride] - (verify ? 0 : 1);
      full[i] = base + n;
      cu[i + 1] = (a += base + n);
      for (int j = 0; j < n; ++j) {
        const int row = i * n + j, len = base + j + 1, history = len / pool * pool;
        expanded[row] = len;
        dsa[row] = min(topk, history) + len - history;
        sum[row + 1] = (b += dsa[row]);
      }
    }
    return;
  }
  I row = (blockIdx.x - 1) / splits, i = row / n, req = requests[i * req_stride];
  if (req < 0 || req >= max_request) return;
  int end = min(width, ((seq[i * stride] + (verify ? n : 0) + 127) / 128) * 128);
  for (int j = ((blockIdx.x - 1) % splits) * 128 + threadIdx.x; j < end; j += splits * 128) {
    int v = table[req * pitch + j];
    pages[row * page_stride + j] = v;
    if (!(j % 64)) real[row * real_stride + j / 64] = v / 64;
  }
}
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

void dsa_pooled_metadata(const Tensor& seq, const Tensor& requests, const Tensor& table, const Tensor& full,
                const Tensor& cu, const Tensor& pages, const Tensor& expanded, const Tensor& dsa,
                const Tensor& sum, const Tensor& real, int batch, int n, int pool, int topk, int splits, bool verify) {
  const c10::cuda::CUDAGuard guard(seq.device());
  const auto rows = batch * n;
  TORCH_CHECK(table.stride(1) == 1 && pages.stride(1) == 1 && real.stride(1) == 1 && pages.size(0) >= rows &&
              real.size(0) >= rows && table.size(1) >= pages.size(1) && real.size(1) * 64 >= pages.size(1) &&
              pool > 0 && full.numel() >= batch && cu.numel() > batch && expanded.numel() >= rows &&
              dsa.numel() >= rows && sum.numel() > rows);
  TORCH_CHECK(n > 0 && (verify || n == 1));
  pooled_tables<<<1 + rows * splits, 128, 0, stream(seq)>>>(
      seq.data_ptr<int>(), requests.data_ptr<I>(), table.data_ptr<int>(), full.data_ptr<int>(),
      cu.data_ptr<int>(), pages.data_ptr<int>(), expanded.data_ptr<int>(), dsa.data_ptr<int>(),
      sum.data_ptr<int>(), real.data_ptr<int>(), batch, n, pages.size(1), pool, topk, splits, seq.stride(0),
      requests.stride(0), table.stride(0), pages.stride(0), real.stride(0), table.size(0), verify);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hc_combine(const Tensor& x, const Tensor& pre, const Tensor& out, const Tensor& gain, double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.size(1) == 4 && x.is_contiguous() && pre.stride(1) == 1 && out.is_contiguous() &&
              out.numel() == x.size(0) * x.size(2) && pre.numel() == x.size(0) * 4);
  if (!x.numel()) return;
  if (gain.defined() && aligned8(x) && aligned8(gain) && aligned8(out) &&
      native_shapes::tensor(x.size(2), [&]<int H>(const auto& policy, bool) {
    same_device(x, {&x, &out, &gain});
    TORCH_CHECK(gain.numel() == H && pre.device() == x.device());
    if (x.size(0) >= policy.prefill_rows)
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

namespace {
// For prefill the scheduler supplies (sequence, 8-token tile) pairs.
// Only the first tile reads or writes state so tiles run independently.
__global__ void prompt_conv(ConvArgs p, const int* offsets, Indices ids, const bool* initial,
                            const int* tiles, I out_stride, I out_channel, I x_channel) {
  int row = tiles ? tiles[blockIdx.x * 2] : blockIdx.x;
  int off = 8 * (tiles ? tiles[blockIdx.x * 2 + 1] : blockIdx.y);
  int c = blockIdx.z * blockDim.x + threadIdx.x;
  if (row < 0 || c >= p.channels) return;
  int first = offsets[row], n = offsets[row + 1] - first;
  const I slot = ids[row];
  if (off >= n || slot < 0 || slot >= p.capacity) return;
  BF* s = p.state + slot * p.ss + c * p.sc;
  const BF* src = p.input + first * p.xr + c * x_channel;
  float history[4], weight[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    I idx = c * p.fr + i * p.fc;
    weight[i] = p.fp ? p.fp[idx] : float(p.weight[idx]);
  }
#pragma unroll
  for (int i = 0; i < 3; ++i)
    history[i] = off ? float(src[(off + i - 3) * p.xr]) : initial[row] ? float(s[i * p.sw]) : 0.f;
  if (!off) {
#pragma unroll
    for (int i = 0; i < 3; ++i) s[i * p.sw] = n + i >= 3 ? src[(n + i - 3) * p.xr] : BF(history[n + i]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (off + j >= n) break;
    history[3] = float(src[(off + j) * p.xr]);
    float v = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) v = fmaf(history[i], weight[i], v);
    p.output[(first + off + j) * out_stride + c * out_channel] = BF(__fdividef(v, 1.f + __expf(-v)));
#pragma unroll
    for (int i = 0; i < 3; ++i) history[i] = history[i + 1];
  }
}
}  // namespace

void kda_prompt(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& ids,
                const Tensor& initial, const Tensor& offsets, const Tensor& tiles, const Tensor& out,
                int longest) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(w.size(1) == 4 && x.size(0) == w.size(0) && x.sizes() == out.sizes() &&
              state.size(1) == x.size(0) && state.size(2) == 3 && initial.numel() >= offsets.numel() - 1 &&
              ids.numel() >= offsets.numel() - 1 && ids.is_contiguous());
  if (!x.numel()) return;
  ConvArgs p{bf(x),
             w.scalar_type() == at::kFloat ? nullptr : bf(w),
             bf(out),
             bf(state),
             nullptr,
             state.stride(0),
             state.stride(1),
             state.stride(2),
             0,
             0,
             0,
             0,
             x.stride(1),
             w.stride(0),
             w.stride(1),
             state.size(0),
             0,
             4,
             int(x.size(0)),
             1,
             w.scalar_type() == at::kFloat ? w.data_ptr<float>() : nullptr};
  const dim3 grid(tiles.defined() ? tiles.size(0) : offsets.numel() - 1,
                  tiles.defined() ? 1 : (longest + 7) / 8, (x.size(0) + 255) / 256);
  prompt_conv<<<grid, 256, 0, stream(x)>>>(p, offsets.data_ptr<int>(), Indices(ids), initial.data_ptr<bool>(),
                                           tiles.defined() ? tiles.data_ptr<int>() : nullptr, out.stride(1),
                                           out.stride(0), x.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// Philox4x32-10. DSpark assigns a counter to each group of four vocabulary entries.
__device__ uint4 markov_bits(uint4 v, unsigned long long seed) {
  unsigned a = seed, b = seed >> 32;
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    constexpr unsigned m = 0xd2511f53u, n = 0xcd9e8d57u;
    v = make_uint4(__umulhi(n, v.z) ^ v.y ^ a, n * v.z, __umulhi(m, v.x) ^ v.w ^ b, m * v.x);
    a += 0x9e3779b9u;
    b += 0xbb67ae85u;
  }
  return v;
}
struct Winner {
  float score;
  int index;
  __device__ void consider(float s, int i) {
    if ((isnan(s) && (!isnan(score) || i < index)) || s > score || (s == score && i < index)) {
      score = s;
      index = i;
    }
  }
  __device__ void warp() {
    for (int d = 16; d; d /= 2)
      consider(__shfl_xor_sync(0xffffffff, score, d), __shfl_xor_sync(0xffffffff, index, d));
  }
  __device__ void block() {
    __shared__ Winner buf[8];
    warp();
    if (!(threadIdx.x % 32)) buf[threadIdx.x / 32] = *this;
    __syncthreads();
    *this = buf[threadIdx.x % 8];
    warp();
  }
};
struct Logits {
  void* ptr;
  I stride;
  int type;
  explicit Logits(const Tensor& x) : ptr(nullptr), stride(0), type(0) {
    if (!x.defined()) return;
    ptr = x.data_ptr();
    stride = x.stride(0);
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat ||
                x.scalar_type() == at::kHalf);
    type = x.scalar_type() == at::kFloat ? 0 : x.scalar_type() == at::kBFloat16 ? 1 : 2;
  }
  __device__ float get(I r, I j) const {
    I i = r * stride + j;
    return !ptr        ? 0.f
           : type == 0 ? static_cast<float*>(ptr)[i]
           : type == 1 ? float(static_cast<BF*>(ptr)[i])
                       : float(static_cast<__half*>(ptr)[i]);
  }
};
__global__ void sample_parts(Logits x, Logits bias, Logits store, const float* temp, const I* offset,
                             float* parts, I key, I step, int start, int width, int padded, int round,
                             bool select) {
  const I r = blockIdx.x;
  int base = blockIdx.y * 1024 + threadIdx.x * 4;
  float t = temp ? temp[r] : 0.f;
  uint4 bits{};
  if (select && t != 0) bits = markov_bits(make_uint4((base + start) / 4, r, step, *offset), key);
  unsigned w[4] = {bits.x, bits.y, bits.z, bits.w};
  Winner win{-CUDART_INF_F, INT_MAX};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = base + j;
    if (col >= padded) continue;
    float s = x.get(r, col);
    if (col < width) s += bias.get(r, col);
    if (round == 1) s = float(BF(s));
    if (round == 2) s = float(__half(s));
    if (store.ptr) {
      I i = r * store.stride + col;
      if (round == 0)
        static_cast<float*>(store.ptr)[i] = s;
      else if (round == 1)
        static_cast<BF*>(store.ptr)[i] = BF(s);
      else
        static_cast<__half*>(store.ptr)[i] = __half(s);
    }
    if (!select || col >= width) continue;
    if (t != 0) s = s / t - logf(-log1pf(-(float(w[j]) + 0.5f) * 0x1p-32f));
    win.consider(s, start + col);
  }
  if (!select) return;
  win.block();
  if (!threadIdx.x) {
    I i = (r * gridDim.y + blockIdx.y) * 2;
    parts[i] = win.score;
    parts[i + 1] = __int_as_float(win.index);
  }
}
__global__ void finish_parts(const float* p, I* result, int parts, int world) {
  Winner win{-CUDART_INF_F, INT_MAX};
  for (int i = threadIdx.x; i < parts * world; i += blockDim.x) {
    I off = ((I(i / parts) * gridDim.x + blockIdx.x) * parts + i % parts) * 2;
    int id = __float_as_int(p[off + 1]) & INT_MAX;
    if (id != INT_MAX) win.consider(p[off], id);
  }
  win.block();
  if (!threadIdx.x) result[blockIdx.x] = win.index;
}
__global__ void verify_tokens(const I* x, const I* y, int* count, I* bonus, I* out, int width) {
  I b = blockIdx.x, i = b * width;
  if (!out) {
    int n = 0;
    while (n + 1 < width && x[i + n + 1] == y[i + n]) ++n;
    count[b] = n;
    bonus[b] = y[i + n];
  } else {
    int n = count[b];
    for (int j = threadIdx.x; j < width; j += blockDim.x)
      out[i + j] = j == n ? bonus[b] : j < n ? x[i + j + 1] : 0;
  }
}
}  // namespace

void markov(const Tensor& x, const Tensor& bias, const Tensor& store, const Tensor& temp,
            const Tensor& offset, const Tensor& parts, int64_t key, int64_t step, int64_t start,
            int64_t width, int round, bool select, bool sample) {
  TORCH_CHECK(!bias.defined() || bias.size(1) >= width);
  TORCH_CHECK(start <= INT_MAX - x.size(1) && parts.size(1) <= 65535);
  sample_parts<<<dim3(x.size(0), parts.size(1)), 256, 0, stream(x)>>>(
      Logits(x), Logits(bias), Logits(store), sample ? temp.data_ptr<float>() : nullptr, offset.data_ptr<I>(),
      parts.data_ptr<float>(), key, step, start, width, x.size(1), round, select);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void markov_finish(const Tensor& parts, const Tensor& result) {
  finish_parts<<<result.numel(), 256, 0, stream(parts)>>>(parts.data_ptr<float>(), result.data_ptr<I>(),
                                                          parts.size(1) / 2, parts.size(0) / result.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dspark_verify(const Tensor& x, const Tensor& y, const Tensor& count, const Tensor& bonus,
                   const Tensor& out) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &count, &bonus});
  TORCH_CHECK(x.size(0) == count.numel() && bonus.numel() == count.numel() && x.size(1) > 0);
  const bool write = out.defined();
  const Tensor& target = write ? out : y;
  same_device(x, {&target});
  TORCH_CHECK(target.numel() == x.numel());
  verify_tokens<<<x.size(0), write ? 32 : 1, 0, stream(x)>>>(
      x.data_ptr<I>(), write ? nullptr : y.data_ptr<I>(), count.data_ptr<int>(), bonus.data_ptr<I>(),
      write ? out.data_ptr<I>() : nullptr, x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__global__ void hash_ngram(Indices ids, Indices positions, Indices slots, Indices starts, Indices loc,
                           int* hist, const I* map, const I* mult, const I* primes, const I* offsets, I* out,
                           int* tokens, I real, I bs, I capacity, I vocab, I pad, int n, int layers,
                           int heads, bool external) {
  const I t = blockIdx.x;
  __shared__ I compressed[32];
  if (!threadIdx.x) {
    I r = t, off = 0;
    if (tokens && t < real) {
      I lo = 0, hi = bs;
      while (lo < hi) {
        I mid = (lo + hi) / 2;
        if (starts[mid] <= t)
          lo = mid + 1;
        else
          hi = mid;
      }
      r = lo ? lo - 1 : 0;
      off = t - starts[r];
    }
    const I row = t >= real ? 0 : external ? r : slots[r];
    const bool live = t < real && row >= 0 && row < capacity;
    const I pos = live ? positions[t] : -1;
    // Read the entire history before updating the same slot in decode mode.
    int raw[32];
    for (int s = 0; s < n; ++s) {
      I tok = !live ? 0 : s <= off ? ids[t - s] : hist[row * (n - 1) + n - 1 - s + off];
      raw[s] = tok;
      compressed[s] = s <= pos && tok >= 0 && tok < vocab ? map[tok] : pad;
      if (tokens) tokens[t * n + s] = tok;
    }
    if (!tokens && live && loc[t] != 0)
      for (int s = 0; s < n - 1; ++s) hist[row * (n - 1) + n - 2 - s] = raw[s];
  }
  __syncthreads();
  int columns = layers * (n - 1) * heads;
  for (int c = threadIdx.x; c < columns; c += blockDim.x) {
    int l = c / ((n - 1) * heads), depth = 1 + c / heads % (n - 1);
    uint64_t bits = 0;
    for (int s = 0; s <= depth; ++s) bits ^= uint64_t(compressed[s]) * uint64_t(mult[l * n + s]);
    out[t * columns + c] = I(bits) % primes[c] + offsets[c];
  }
}
__global__ void commit_ngram(int* hist, const int* tokens, Indices slots, Indices starts, Indices lengths,
                             Indices loc, I total, I capacity, int n, I count) {
  I r = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= count || lengths[r] <= 0) return;
  I row = slots[r], last = starts[r] + lengths[r] - 1;
  last = last < 0 ? 0 : last >= total ? total - 1 : last;
  if (row >= 0 && row < capacity && loc[last])
    for (int s = 0; s < n - 1; ++s) hist[row * (n - 1) + n - 2 - s] = tokens[last * n + s];
}
// A 256-wide FP8 Engram row maps to one warp. Each lane issues
// one aligned payload read and stores eight consecutive BF16 values.
__global__ void gather_fp8_rows(const uint2* w, const unsigned char* scales, Indices ids,
                                const I* dest, Values8* out, I start, I rows, I count) {
  const I t = I(blockIdx.x) * 4 + threadIdx.x / 32;
  if (t >= count) return;
  const int lane = threadIdx.x % 32;
  const I r = ids[t] - start, dst = dest ? dest[t] : t;
  Values8 vals{};
  if (r >= 0 && r < rows) {
    const auto data = w[r * 32 + lane];
    unsigned e = scales[r * 8 + lane / 4];
    float scale = e ? __uint_as_float(e << 23) : 0x1p-127f;
#pragma unroll
    for (int i = 0; i < 8; ++i) vals.v[i] = BF(float(reinterpret_cast<const F8*>(&data)[i]) * scale);
  }
  out[dst * 32 + lane] = vals;
}
__global__ void gather_ngram(const unsigned char* w, const unsigned char* scales, Indices ids, const I* dest,
                             BF* out, I start, I rows, int d, bool packed) {
  I t = blockIdx.x, r = ids[t] - start, dst = dest ? dest[t] : t;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float x = 0;
    if (r >= 0 && r < rows) {
      if (packed) {
        unsigned nib = (w[(r * d + i) / 2] >> (4 * (i % 2))) & 15u, mag = nib & 7u;
        x = __uint_as_float(((mag >= 2 ? mag + 252 : mag * 252) << 22) | ((nib & 8u) << 28));
      } else
        x = float(reinterpret_cast<const F8*>(w)[r * d + i]);
      unsigned e = scales[(r * d + i) / 32];
      x *= e ? __uint_as_float(e << 23) : 0x1p-127f;
    }
    out[dst * d + i] = BF(x);
  }
}
template<int H>
__global__ void gate_striped(const Values8* x, const Values8* kv, const Values8* q, const Values8* k,
                         Indices ids, Values8* out, float eps, float clamp, I image, bool mask) {
  __shared__ float buf[3][4];
  I r = blockIdx.x, h = r % 4, b = r / 4;
  float xx[H / 1024], kk[H / 1024], dot[H / 1024];
  Values8 values[H / 1024];
#pragma unroll
  for (int s = 0; s < H / 1024; ++s) {
    int j = threadIdx.x + 128 * s;
    auto a = x[r * (H / 8) + j], y = kv[(b * 5 + h) * (H / 8) + j];
    auto qw = q[h * (H / 8) + j], kw = k[h * (H / 8) + j];
    values[s] = a;
    float aa[8], yy[8], xy[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float u = float(a.v[i]), v = float(y.v[i]);
      aa[i] = u * u;
      yy[i] = v * v;
      xy[i] = __fmul_rn(u * (float(qw.v[i]) * float(kw.v[i])), v);
    }
    xx[s] = reduce8(aa);
    kk[s] = reduce8(yy);
    dot[s] = reduce8(xy);
  }
  float u = rsqrtf(__fmul_rn(reduce_stripes(xx, buf[0]), 1.f / H) + eps);
  float v = rsqrtf(__fmul_rn(reduce_stripes(kk, buf[1]), 1.f / H) + eps);
  float z = reduce_stripes(dot, buf[2]) * (u * v) * native_shapes::GateScale<H>::value;
  float gate = __fdividef(1.f, 1.f + __expf(-copysignf(approx_sqrt(fmaxf(fabsf(z), clamp)), z)));
  bool skip = mask && ids[b] == image;
#pragma unroll
  for (int s = 0; s < H / 1024; ++s) {
    int j = threadIdx.x + 128 * s;
    auto side = kv[(b * 5 + 4) * (H / 8) + j];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (!skip) values[s].v[i] = BF(__fmul_rn(gate, float(side.v[i])) + float(values[s].v[i]));
    out[r * (H / 8) + j] = values[s];
  }
}
__global__ void gate_ngram(const BF* x, const BF* kv, const BF* q, const BF* k, Indices ids, BF* out, int hc,
                           int dim, float eps, float clamp, I image, bool mask) {
  I r = blockIdx.x, h = r % hc, b = r / hc;
  __shared__ float buf[8];
  float xx = 0, kk = 0, dot = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float a = float(x[r * dim + i]), y = float(kv[(b * (hc + 1) + h) * dim + i]);
    float weight = float(q[h * dim + i]) * float(k[h * dim + i]);
    xx += a * a;
    kk += y * y;
    dot += a * weight * y;
  }
  xx = row_sum(xx, buf);
  kk = row_sum(kk, buf);
  dot = row_sum(dot, buf) * rsqrtf(xx / dim + eps) * rsqrtf(kk / dim + eps) * rsqrtf(float(dim));
  float gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), clamp)), dot)));
  bool skip = mask && ids[b] == image;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    out[r * dim + i] =
        skip ? x[r * dim + i] : BF(float(x[r * dim + i]) + gate * float(kv[(b * (hc + 1) + hc) * dim + i]));
}
}  // namespace

void engram_hash(const Tensor& ids, const Tensor& pos, const Tensor& slots, const Tensor& starts,
                 const Tensor& loc, const Tensor& history, const Tensor& map, const Tensor& mult,
                 const Tensor& primes, const Tensor& offsets, const Tensor& out, const Tensor& tokens,
                 int64_t real, int64_t pad, bool external) {
  const bool extend = tokens.defined();
  TORCH_CHECK(mult.size(1) <= 32 && (slots.numel() || real == 0));
  hash_ngram<<<ids.numel(), 128, 0, stream(ids)>>>(
      Indices(ids), Indices(pos), Indices(slots), Indices(extend ? starts : slots), Indices(loc),
      history.data_ptr<int>(), map.data_ptr<I>(), mult.data_ptr<I>(), primes.data_ptr<I>(),
      offsets.data_ptr<I>(), out.data_ptr<I>(), extend ? tokens.data_ptr<int>() : nullptr, real,
      slots.numel(), history.size(0), map.numel(), pad, mult.size(1), mult.size(0), primes.size(2), external);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engram_commit(const Tensor& history, const Tensor& tokens, const Tensor& slots, const Tensor& starts,
                   const Tensor& lengths, const Tensor& loc) {
  const c10::cuda::CUDAGuard guard(history.device());
  if (!tokens.size(0) || !slots.numel()) return;
  commit_ngram<<<(slots.numel() + 127) / 128, 128, 0, stream(history)>>>(
      history.data_ptr<int>(), tokens.data_ptr<int>(), Indices(slots), Indices(starts), Indices(lengths),
      Indices(loc), tokens.size(0), history.size(0), tokens.size(1), slots.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engram_gather(const Tensor& w, const Tensor& scale, const Tensor& ids, const Tensor& dest,
                   const Tensor& out, int64_t start) {
  const c10::cuda::CUDAGuard guard(ids.device());
  const int d = out.size(-1);
  bool fp4 = w.scalar_type() == at::kByte;
  TORCH_CHECK(d % 32 == 0 && w.element_size() == 1 && scale.element_size() == 1 && w.is_contiguous() &&
              scale.is_contiguous() && d == (fp4 ? 2 : 1) * w.size(1) &&
              scale.numel() == w.size(0) * (d / 32));
  if (!fp4 && d == 256 && aligned8(w) && aligned8(out) && ids.numel()) {
    gather_fp8_rows<<<(ids.numel() + 3) / 4, 128, 0, stream(ids)>>>(
        static_cast<const uint2*>(w.data_ptr()), static_cast<const unsigned char*>(scale.data_ptr()),
        Indices(ids), dest.defined() ? dest.data_ptr<I>() : nullptr, reinterpret_cast<Values8*>(bf(out)),
        start, w.size(0), ids.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  gather_ngram<<<ids.numel(), 128, 0, stream(ids)>>>(
      static_cast<const unsigned char*>(w.data_ptr()), static_cast<const unsigned char*>(scale.data_ptr()),
      Indices(ids), dest.defined() ? dest.data_ptr<I>() : nullptr, bf(out), start, w.size(0), d, fp4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engram_gate(const Tensor& x, const Tensor& kv, const Tensor& q, const Tensor& k, const Tensor& ids,
                 const Tensor& out, float eps, float clamp, int64_t image) {
  if (x.size(1) == 4 && aligned8(x) && aligned8(kv) &&
      aligned8(q) && aligned8(k) && aligned8(out) &&
      native_shapes::tensor(x.size(2), [&]<int H>(const auto&, bool) {
    gate_striped<H><<<x.size(0) * 4, 128, 0, stream(x)>>>(
        reinterpret_cast<const Values8*>(bf(x)), reinterpret_cast<const Values8*>(bf(kv)),
        reinterpret_cast<const Values8*>(bf(q)), reinterpret_cast<const Values8*>(bf(k)),
        ids.defined() ? Indices(ids) : Indices(), reinterpret_cast<Values8*>(bf(out)), eps, clamp, image,
        ids.defined());
  })) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  gate_ngram<<<x.size(0) * x.size(1), 256, 0, stream(x)>>>(
      bf(x), bf(kv), bf(q), bf(k), ids.defined() ? Indices(ids) : Indices(), bf(out), x.size(1), x.size(2),
      eps, clamp, image, ids.defined());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// A page stores packed keys followed by one padded scale row per key.
template<int D, int Rotary, int Group>
struct KeyLayout {
  static constexpr int key_bytes = D + Rotary;
  static constexpr int scale_bytes = ((D - Rotary) / Group + 7) / 8 * 8;
};
template<int key_dim, int Rotary, int scale_group>
__global__ void unpack_dsv4(const unsigned char* cache, const int* loc, BF* out, int page, I stride,
                            I pages) {
  using Layout = KeyLayout<key_dim, Rotary, scale_group>;
  constexpr int fp8_cols = key_dim - Rotary;
  constexpr int key_bytes = Layout::key_bytes, scale_bytes = Layout::scale_bytes;
  I t = blockIdx.x, id = loc[t];
  bool valid = id >= 0 && id / page < pages;
  const auto* p = cache + (valid ? id / page * stride : 0);
  I j = valid ? id % page : 0;
  for (int c = threadIdx.x; c < key_dim; c += blockDim.x) {
    BF value = BF(0.f);
    if (valid && c < fp8_cols) {
      float f = float(reinterpret_cast<const F8*>(p + key_bytes * j)[c]);
      value = BF(ldexpf(f, int(p[key_bytes * page + scale_bytes * j + c / scale_group]) - 127));
    } else if (valid)
      value = reinterpret_cast<const BF*>(p + key_bytes * j + fp8_cols)[c - fp8_cols];
    out[t * key_dim + c] = value;
  }
}
__global__ void gather_keys(const unsigned char* cache, Indices pages, Indices lens, unsigned char* k,
                            unsigned char* scale, int page, int d, I pitch, I capacity, I total) {
  int b = blockIdx.y;
  I start = 0;
  for (int i = 0; i < b; ++i) start += lens[i];
  for (I t = I(blockIdx.x) * 8 + threadIdx.x / 32; t < lens[b] && start + t < total; t += gridDim.x * 8) {
    I p = pages[b * pitch + t / page];
    if (p < 0 || p >= capacity) continue;
    const auto* src = cache + p * page * (d + 4);
    int lane = threadIdx.x % 32;
    for (int i = lane; i < d; i += 32) k[(start + t) * d + i] = src[(t % page) * d + i];
    if (lane < 4) scale[(start + t) * 4 + lane] = src[page * d + (t % page) * 4 + lane];
  }
}
__global__ void map_window(const int* table, const I* map, Indices slots, const int* lengths,
                           const int* first, const int* offsets, int* output, I stride, I rows, I capacity,
                           int window, int width) {
  I b = blockIdx.y, r = slots[b], n = lengths[b];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (first ? n : width); i += gridDim.x * blockDim.x) {
    I col = first ? first[b] + i : i < window ? n - 1 - i : -1;
    I id = r >= 0 && r < rows && col >= 0 && col < stride ? table[r * stride + col] : -1;
    output[(first ? offsets[b] : b * width) + i] = id >= 0 && id < capacity ? int(map[id]) : -1;
  }
}
__global__ void merge_window(const int* top, const int* start, const int* pos, const int* seq,
                             const int* gather, const int* base, const int* sw, int* out, int* lens, int rows,
                             int pitch, int width, int k, int ratio, int window) {
  I t = blockIdx.x;
  int b = 0, hi = rows;
  while (b + 1 < hi) {
    int m = (b + hi) / 2;
    if (start[m] - start[0] <= t)
      b = m;
    else
      hi = m;
  }
  int end = t < start[rows] - start[0] ? pos[t] + 1 : 0;
  int n = min(end / ratio, k), w = min(end, window);
  int first = sw[b] + end - w - seq[b] + gather[b];
  if (!threadIdx.x) lens[t] = n + w;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    int v = -1;
    if (j < n) {
      int id = top[t * pitch + j];
      if (id >= 0) v = base[b] + id;
    } else if (j < n + w)
      v = first + j - n;
    out[t * width + j] = v;
  }
}
}  // namespace

void dequant_page(const Tensor& cache, const Tensor& loc, const Tensor& out, int page,
                  int rotary_dim, int scale_group) {
  const auto dim = out.size(-1);
  const bool matched = native_shapes::dispatch_kv_page(dim, rotary_dim, scale_group,
      [&]<int D, int Rotary, int Group>() {
        using Layout = KeyLayout<D, Rotary, Group>;
        TORCH_CHECK(page > 0 && out.numel() == loc.numel() * D &&
                    cache.size(1) >= I(page) * (Layout::key_bytes + Layout::scale_bytes),
                    "unsupported native KV page layout");
        unpack_dsv4<D, Rotary, Group><<<loc.numel(), 256, 0, stream(cache)>>>(
            cache.data_ptr<uint8_t>(), loc.data_ptr<int>(), bf(out), page, cache.size(1), cache.size(0));
      });
  TORCH_CHECK(matched, "No native KV layout for width ", dim, ", rotary ", rotary_dim, ", group ", scale_group);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_page(const Tensor& cache, const Tensor& pages, const Tensor& lens, const Tensor& keys,
                 const Tensor& scales, int page, int longest) {
  TORCH_CHECK(lens.numel() <= 65535 && longest > 0);
  gather_keys<<<dim3((longest + 7) / 8, lens.numel()), 256, 0, stream(cache)>>>(
      cache.data_ptr<uint8_t>(), Indices(pages), Indices(lens), keys.data_ptr<uint8_t>(),
      scales.data_ptr<uint8_t>(), page, keys.size(1), pages.size(1), cache.size(0), keys.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_map(const Tensor& table, const Tensor& map, const Tensor& slots, const Tensor& lengths,
             const Tensor& first, const Tensor& offsets, const Tensor& out, int window) {
  TORCH_CHECK(lengths.numel() > 0 && lengths.numel() <= 65535);
  map_window<<<dim3(first.defined() ? 64 : 1, lengths.numel()), 256, 0, stream(table)>>>(
      table.data_ptr<int>(), map.data_ptr<I>(), Indices(slots), lengths.data_ptr<int>(),
      first.defined() ? first.data_ptr<int>() : nullptr,
      offsets.defined() ? offsets.data_ptr<int>() : nullptr, out.data_ptr<int>(), table.stride(0),
      table.size(0), map.numel(), window, out.numel() / lengths.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_combine(const Tensor& top, const Tensor& start, const Tensor& pos, const Tensor& seq,
                 const Tensor& gather, const Tensor& base, const Tensor& sw, const Tensor& out,
                 const Tensor& lens, int k, int ratio, int window) {
  merge_window<<<top.size(0), 256, 0, stream(top)>>>(
      top.data_ptr<int>(), start.data_ptr<int>(), pos.data_ptr<int>(), seq.data_ptr<int>(),
      gather.data_ptr<int>(), base.data_ptr<int>(), sw.data_ptr<int>(), out.data_ptr<int>(),
      lens.data_ptr<int>(), seq.numel(), top.stride(0), out.size(1), k, ratio, window);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// Each warp rotates one head. Only the rotary suffix is read and written.
// Match _inverse_rope_tail(INVERSE=False): round both sine products before
// the cosine FMAs. Contracting the other product can change a BF16 result.
__global__ void rotate_query(BF* x, const float* table, Indices positions, I row_stride,
                             I head_stride, I heads, I width, I table_rows) {
  const I t = blockIdx.x;
  const I h = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
  if (h >= heads) return;
  const I pos = positions[t];
  if (pos < 0 || pos >= table_rows) return;
  BF* tail = x + t * row_stride + h * head_stride;
  const float* freq = table + pos * width;
  for (I j = 2 * (threadIdx.x % 32); j < width; j += 64) {
    const float a = float(tail[j]), b = float(tail[j + 1]);
    const float c = freq[j], s = freq[j + 1];
    tail[j] = BF(fmaf(a, c, -__fmul_rn(b, s)));
    tail[j + 1] = BF(fmaf(b, c, __fmul_rn(a, s)));
  }
}
}  // namespace

void query_rope_tail(const Tensor& tail, const Tensor& freqs, const Tensor& positions) {
  const c10::cuda::CUDAGuard guard(tail.device());
  same_device(tail, {&freqs, &positions});
  TORCH_CHECK(tail.dim() == 3 && tail.stride(2) == 1 && tail.size(2) % 2 == 0 &&
              tail.stride(1) >= tail.size(2) && tail.stride(0) >= tail.size(1) * tail.stride(1) &&
              freqs.dim() == 2 && freqs.size(1) == tail.size(2) &&
              positions.dim() == 1 && positions.size(0) == tail.size(0));
  if (!tail.numel()) return;
  rotate_query<<<dim3(tail.size(0), (tail.size(1) + 3) / 4), 128, 0, stream(tail)>>>(
      bf(tail), freqs.data_ptr<float>(), Indices(positions), tail.stride(0), tail.stride(1),
      tail.size(1), tail.size(2), freqs.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__device__ float maxabs32(float a, int group) {
  a = fabsf(a);
  for (int j = group / 2; j; j /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, j));
  return a;
}
__device__ float round_scale(float x) {
  unsigned u = __float_as_uint(x);
  return __uint_as_float((u + 0x7fffffu) & 0x7f800000u);
}
__device__ float fp4_round(float x, float scale) {
  float v = fminf(6.f, fabsf(x / scale));
  float step = v < 2.f ? .5f : v < 4.f ? 1.f : 2.f;
  return x == 0.f ? 0.f : copysignf(rintf(v / step) * step * scale, x);
}
// Mode 0 is fake quantization for prefill, 1 produces weighted FP8 queries,
// and 2 writes the compressed keys and FP32 page scales.
template <int Mode>
__global__ void index_rope(const BF* x, const float* f, Indices pos, Indices loc, const BF* gain, const BF* w,
                           BF* fake, F8* q, float* weights, unsigned char* cache, I pages, I pitch, int page,
                           int heads, int d, int rope, I nf, int ratio, float eps, bool compressed,
                           float factor) {
  __shared__ float buf[32];
  I r = blockIdx.x, b = r / heads;
  int i = threadIdx.x;
  I position = Mode ? pos[b] : b;
  if constexpr (Mode == 2) {
    if (loc[b] < 0 || loc[b] >= pages * page || (position + 1) % ratio) return;
    position = position / ratio * ratio;
  }
  if (position < 0 || position >= nf) return;
  float v = float(x[r * d + i]);
  if constexpr (Mode == 2) {
    float norm = rsqrtf(row_sum(v * v, buf) / d + eps);
    v = float(BF(v * norm * float(gain[i])));
  }
  float pair = __shfl_xor_sync(0xffffffff, v, 1);
  if (i >= d - rope) {
    I j = position * rope + (i / 2) * 2 - d + rope;
    // Round the cross term first on both lanes. Reversing contraction
    // on odd lanes can cross a BF16 rounding boundary before FP4 packing.
    const float cross = __fmul_rn(pair, f[j + 1]);
    v = float(BF(fmaf(v, f[j], (i & 1) ? cross : -cross)));
  }
  float peak = maxabs32(v, compressed ? 16 : 32);
  float scale = compressed ? float(F8(fminf(448.f, fmaxf(0x1p-9f, peak * (1.f / 6.f)))))
                           : round_scale(fmaxf(peak, 6.f * 0x1p-126f) * (1.f / 6.f));
  v = fp4_round(v, scale);
  if constexpr (Mode == 0) {
    fake[r * d + i] = BF(v);
    return;
  }
  if constexpr (Mode == 2) {
    v = float(BF(v));
    v = fp4_round(v, round_scale(fmaxf(maxabs32(v, 32) / 6.f, 1.e-4f)));
  }
  float mx = maxabs32(v, 32);
  if (i % 32 == 0) buf[i / 32] = mx;
  __syncthreads();
  mx = maxabs32(i % 32 < d / 32 ? buf[i % 32] : 0.f, 32);
  float pack = exp2f(ceilf(log2f(fmaxf(mx, 1.e-4f) / 448.f)));
  if constexpr (Mode == 1) {
    q[r * d + i] = F8(v / pack);
    if (!i) weights[r] = float(BF(float(w[r]) * factor)) * pack;
  } else if constexpr (Mode == 2) {
    I slot = loc[b];
    auto* p = cache + slot / page * pitch;
    reinterpret_cast<F8*>(p)[slot % page * d + i] = F8(v / pack);
    if (!i) reinterpret_cast<float*>(p + page * d)[slot % page] = pack;
  }
}
__global__ void upcast_rows(const BF* src, float* out, const int* lens, const bool* keep, I width, I pitch,
                            I kp) {
  I b = blockIdx.y;
  for (I i = I(blockIdx.x) * 256 + threadIdx.x; i < width; i += gridDim.x * 256)
    out[b * pitch + i] =
        (i < lens[b] && (!keep || keep[b * kp + i])) ? float(src[b * pitch + i]) : -CUDART_INF_F;
}
// Sort selected compressed indices before mapping them to physical page slots.
__global__ void page_topk(const int* idx, const float* scores, const int* lens, const I* req,
                          const int* table, int* pages, int* raw, I n, int k, int width, int outdim, I is,
                          I ss, I ts, I ps, I rs, int ratio, bool mask, int size, I rows) {
  extern __shared__ int items[];
  I b = blockIdx.x;
  for (int j = threadIdx.x; j < size; j += blockDim.x) {
    int v = b < n && j < k ? idx[b * is + j] : width;
    items[j] = v < 0 || v >= width || (mask && !(scores[b * ss + v] > -CUDART_INF_F)) ? width : v;
  }
  __syncthreads();
  for (int span = 2; span <= size; span *= 2) {
    for (int gap = span / 2; gap; gap /= 2) {
      for (int j = threadIdx.x; j < size / 2; j += blockDim.x) {
        int i = j * 2 - (j % gap);
        int a = items[i], c = items[i + gap];
        if ((i & span) ? a < c : a > c) {
          items[i] = c;
          items[i + gap] = a;
        }
      }
      __syncthreads();
    }
  }
  for (int j = threadIdx.x; j < outdim; j += blockDim.x) {
    int v = j < k ? items[j] : width;
    bool valid = b < n && v < width && v < lens[b] && req[b] >= 0 && req[b] < rows;
    pages[b * ps + j] = valid ? table[req[b] * ts + I(v) * ratio] / ratio : -1;
    if (raw) raw[b * rs + j] = valid ? v : -1;
  }
}
}  // namespace

void index_fake(const Tensor& x, const Tensor& f, const Tensor& out, bool compressed) {
  const int d = x.size(-1);
  TORCH_CHECK(d <= 1024 && d % 32 == 0);
  index_rope<0><<<x.numel() / d, d, 0, stream(x)>>>(
      bf(x), f.data_ptr<float>(), Indices(), Indices(), nullptr, nullptr, bf(out), nullptr, nullptr, nullptr,
      0, 0, 0, x.numel() / d / x.size(0), d, f.size(1), f.size(0), 1, 0, compressed, 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void index_q(const Tensor& x, const Tensor& f, const Tensor& pos, const Tensor& w, const Tensor& q,
             const Tensor& weights) {
  TORCH_CHECK(native_shapes::index_dim(x.size(-1)) && x.size(0) == pos.numel() &&
              w.numel() == x.numel() / x.size(-1) &&
              f.is_contiguous());
  index_rope<1><<<w.numel(), 128, 0, stream(x)>>>(bf(x), f.data_ptr<float>(), Indices(pos), Indices(),
                                                  nullptr, bf(w), nullptr, fp8(q), weights.data_ptr<float>(),
                                                  nullptr, 0, 0, 0, x.size(1), 128, f.size(1), f.size(0), 1,
                                                  0, false, 1.f / sqrtf(128.f) / sqrtf(float(x.size(1))));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void index_k(const Tensor& x, const Tensor& f, const Tensor& pos, const Tensor& loc, const Tensor& gain,
             const Tensor& cache, int page, int ratio, float eps) {
  TORCH_CHECK(native_shapes::index_dim(x.size(-1)) && x.numel() == pos.numel() * x.size(-1) &&
              loc.numel() >= pos.numel() && gain.numel() == x.size(-1) && f.is_contiguous() &&
              page > 0 && cache.stride(0) >= page * (x.size(-1) + 4));
  index_rope<2><<<pos.numel(), 128, 0, stream(x)>>>(bf(x), f.data_ptr<float>(), Indices(pos), Indices(loc),
                                                    bf(gain), nullptr, nullptr, nullptr, nullptr,
                                                    cache.data_ptr<uint8_t>(), cache.size(0), cache.stride(0),
                                                    page, 1, 128, f.size(1), f.size(0), ratio, eps, false, 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void index_upcast(const Tensor& src, const Tensor& lengths, const Tensor& keep, const Tensor& out) {
  TORCH_CHECK(src.size(0) <= 65535);
  upcast_rows<<<dim3(128, src.size(0)), 256, 0, stream(src)>>>(
      bf(src), out.data_ptr<float>(), lengths.data_ptr<int>(),
      keep.defined() ? keep.data_ptr<bool>() : nullptr, src.size(1), src.stride(0),
      keep.defined() ? keep.stride(0) : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void index_finish(const Tensor& idx, const Tensor& scores, const Tensor& lens, const Tensor& req,
                  const Tensor& table, const Tensor& pages, const Tensor& raw, int ratio, bool mask) {
  int n = 1;
  TORCH_CHECK(idx.size(1) <= 8192);
  while (n < idx.size(1)) n *= 2;
  page_topk<<<pages.size(0), 256, n * sizeof(int), stream(idx)>>>(
      idx.data_ptr<int>(), scores.data_ptr<float>(), lens.data_ptr<int>(), req.data_ptr<I>(),
      table.data_ptr<int>(), pages.data_ptr<int>(), raw.defined() ? raw.data_ptr<int>() : nullptr,
      idx.size(0), idx.size(1), scores.size(1), pages.size(1), idx.stride(0), scores.stride(0),
      table.stride(0), pages.stride(0), raw.defined() ? raw.stride(0) : 0, ratio, mask, n, table.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// One warp group computes 64 keys by 128 heads. Store query heads
// 0,4,1,5,2,6,3,7 within each octet so that a lane can accumulate its
// entire modulo-four chain in order without shuffling intermediate values.
__global__ void score_dense(const int4* q, const int4* k, const BF* w, BF* out, float* fp,
                            int width, int queries) {
  __shared__ __align__(1024) int4 tile[2][192 * 8];
  const int t = threadIdx.x, first = blockIdx.x * 64, base = blockIdx.y * 4;
  const int lane = t & 31;
#pragma unroll
  for (int i = 0; i < 24; ++i) {
    int row = i * 8 + t / 16;
    int vec = t & 15;
    auto* dst = &tile[vec / 8][row * 8 + ((vec & 7) ^ (row & 7))];
    if (i < 8) {
      int id = first + row;
      hc_copy(dst, k + (id < width ? id : 0) * 16 + vec, id < width);
    } else {
      int head = base * 32 + (row - 64) / 8 * 8 + (row % 8) / 2 + (row % 2) * 4;
      hc_copy(dst, q + (head < queries * 32 ? head : 0) * 16 + vec, head < queries * 32);
    }
    if (i == 11) asm volatile("cp.async.commit_group;" ::: "memory");
  }
  asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  float d[64] = {};
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    unsigned long long ka = (1ULL << 62) | (64ULL << 32) | (1ULL << 16) |
                            (__cvta_generic_to_shared(tile[i / 4]) >> 4);
    ka += (i % 4) * 2;
    asm volatile(
        "{.reg .pred p; setp.ne.b32 p, 1, 0;"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;}"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(ka), "l"(ka + 512) : "memory");
  }
  asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (base + r >= queries) break;
    float sum[2] = {};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const auto* weight = w + (base + r) * 32 + h * 8 + lane % 4;
      const auto scale = __halves2bfloat162(weight[0], weight[4]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const auto* v = d + r * 16 + h * 4 + j * 2;
        auto pair = __floats2bfloat162_rn(fmaxf(v[0], 0.f), fmaxf(v[1], 0.f));
        auto product = __bfloat1622float2(__hmul2(pair, scale));
        sum[j] += product.x;
        sum[j] += product.y;
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int col = first + t / 32 * 16 + lane / 4 + 8 * j;
      float v = sum[j];
#pragma unroll
      for (int p = 1; p < 4; ++p) v += __shfl_sync(0xffffffff, sum[j], p, 4);
      if (lane % 4 == 0 && col < width) {
        auto z = BF(v);
        if (out) out[(base + r) * width + col] = z;
        else fp[(base + r) * width + col] = float(z);
      }
    }
  }
}

// Candidate lists differ per row. Each CTA scores one query against
// 128 selected keys. Swizzle each
// 16-byte vector so ldmatrix can read eight rows
// without mapping them all to the same bank.
__device__ __forceinline__ void load_fragment(const int4* tile, int row, int step, unsigned (&v)[4]) {
  const int lane = threadIdx.x & 31;
  row += lane & 15;
  const auto addr = __cvta_generic_to_shared(tile + row * 16 + ((step * 2 + (lane >> 4)) ^ (row & 7)));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(unsigned(addr)));
}

__global__ void score_candidates(const BF* q, const BF* k, const BF* w, Indices blocks, Indices lens, BF* dst,
                            float* fp, int width, int keys, I bs, I cs, int size, int queries) {
  constexpr int nk = 128;
  constexpr int nq = 1;
  constexpr int warps = nk / 32;
  __shared__ int4 tile[(nk + nq * 32) * 16];
  extern __shared__ int valid[];
  const int t = threadIdx.x, warp = t / 32, lane = t & 31;
  const I base = blockIdx.y * nq;
  const I r = base + warp / warps;
  const int first = blockIdx.x * nk;
  // Half a warp loads a contiguous 128-element key or query head.
  const int vec = t & 15;
#pragma unroll
  for (int i = 0; i < nk + nq * 32; i += nq * warps * 2) {
    const int row = i + t / 16;
    int4 v;
    if (i < nk) {
      const int j = first + row;
      I id = j;
      if (j < width) id = blocks[r * bs + (j / size) * cs] * size + j % size;
      const bool ok = j < width && id >= 0 && id < keys && id < lens[r];
      if (!vec) valid[row] = ok;
      v = ok ? reinterpret_cast<const int4*>(k)[id * 16 + vec] : make_int4(0, 0, 0, 0);
    } else {
      const I head = base * 32 + row - nk;
      v = head < I(queries) * 32 ? reinterpret_cast<const int4*>(q)[head * 16 + vec] : make_int4(0, 0, 0, 0);
    }
    tile[row * 16 + (vec ^ (row & 7))] = v;
  }
  __syncthreads();
  if (r >= queries) return;
  const int query = nk + (warp / warps) * 32;
  const int key = (warp % warps) * 32;
  // K @ Q^T. Each lane accumulates two adjacent heads for four keys.
  float acc[2][4][4] = {};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    unsigned b[2][4];
    load_fragment(tile, query, step, b[0]);
    load_fragment(tile, query + 16, step, b[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      unsigned a[4];
      load_fragment(tile, key + 16 * i, step, a);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float* d = acc[i][h];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                       "r"(b[h / 2][h % 2]), "r"(b[h / 2][2 + h % 2]));
      }
    }
  }
  // Match the BF16 dot and product boundaries, then the four FP32
  // accumulation chains (heads 0,4,...,28 through 3,7,...,31).
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    float x = 0, y = 0;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const auto* d = acc[p / 2][h] + 2 * (p % 2);
      const auto a = __floats2bfloat162_rn(fmaxf(d[0], 0.f), fmaxf(d[1], 0.f));
      const auto gain = reinterpret_cast<const __nv_bfloat162*>(w)[r * 16 + h * 4 + lane % 4];
      const auto pair = __hmul2(a, gain);
      const auto other = __shfl_xor_sync(0xffffffff, pair, 2);
      const auto l = __bfloat1622float2(pair), u = __bfloat1622float2(other);
      x += l.x;
      y += l.y;
      x += u.x;
      y += u.y;
    }
    const float z = __shfl_xor_sync(0xffffffff, x, 1);
    const float last = __shfl_xor_sync(0xffffffff, y, 1);
    const int row = key + p * 8 + lane / 4;
    if (lane % 4 == 0 && first + row < width) {
      const BF v = BF(valid[row] ? x + y + z + last : -CUDART_INF_F);
      if (dst) dst[r * width + first + row] = v;
      else fp[r * width + first + row] = float(v);
    }
  }
}

// One warp computes the query heads against 16 selected keys. Keep the two
// BF16 rounding points and the four interleaved accumulation chains.
template<int Heads, int D>
__global__ void score_keys(const BF* q, const BF* k, const BF* w, Indices blocks, Indices lens, BF* dst,
                           float* fp, int width, int keys, I bs, I cs, int size) {
  using namespace nvcuda;
  __shared__ __align__(32) BF tile[4][16][D];
  __shared__ __align__(32) float dots[4][Heads][16];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  I r = blockIdx.y;
  int start = blockIdx.x * 64 + warp * 16;
  if (start >= width) return;
  int j = start + lane % 16;
  I id = j;
  if (size && j < width) id = blocks[r * bs + (j / size) * cs] * size + j % size;
  bool valid = j < width && id >= 0 && id < keys && (!size || id < lens[r]);
  // Two lanes per key load alternate halves of each 16-element segment.
  for (int i = 0; i < D; i += 16) {
    int col = i + (lane / 16) * 8;
    *reinterpret_cast<int4*>(&tile[warp][lane % 16][col]) =
        valid ? *reinterpret_cast<const int4*>(k + id * D + col) : make_int4(0, 0, 0, 0);
  }
  __syncwarp();
  for (int h = 0; h < Heads; h += 16) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
#pragma unroll
    for (int i = 0; i < D; i += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, BF, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, BF, wmma::col_major> b;
      wmma::load_matrix_sync(a, q + (r * Heads + h) * D + i, D);
      wmma::load_matrix_sync(b, &tile[warp][0][i], D);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(&dots[warp][h][0], acc, 16, wmma::mem_row_major);
  }
  __syncwarp();
  if (lane >= 16 || j >= width) return;
  float sums[4] = {};
#pragma unroll
  for (int h = 0; h < Heads; ++h)
    sums[h % 4] += float(BF(fmaxf(float(BF(dots[warp][h][lane])), 0.f) * float(w[r * Heads + h])));
  BF v = BF(valid ? sums[0] + sums[1] + sums[2] + sums[3] : -CUDART_INF_F);
  if (dst)
    dst[r * width + j] = v;
  else
    fp[r * width + j] = float(v);
}
}  // namespace

void index_scores(const Tensor& q, const Tensor& k, const Tensor& w, const Tensor& blocks, const Tensor& lens,
                  const Tensor& out, int size) {
  const c10::cuda::CUDAGuard guard(q.device());
  same_device(q, {&q, &k, &w, &out});
  const auto* policy = native_shapes::indexer(q.size(1), q.size(2));
  TORCH_CHECK(policy, "No native index scores for ", q.size(1), " heads of width ", q.size(2));
  TORCH_CHECK(k.size(1) == q.size(2) && w.numel() == q.size(0) * q.size(1) &&
              q.size(0) <= 65535 &&
              (!size || (blocks.size(1) * size == out.size(1) && lens.is_contiguous())));
  if (!out.numel()) return;
  bool wide = out.scalar_type() == at::kFloat;
  if (q.size(1) == 32 && out.size(1) >= policy->tensor_min_columns && aligned8(q) && aligned8(k) && aligned8(w)) {
    if (!size) {
      TORCH_CHECK(out.size(1) == k.size(0));
      score_dense<<<dim3((out.size(1) + 63) / 64, (q.size(0) + 3) / 4), 128, 0, stream(q)>>>(
          reinterpret_cast<const int4*>(bf(q)), reinterpret_cast<const int4*>(bf(k)), bf(w),
          wide ? nullptr : bf(out), wide ? out.data_ptr<float>() : nullptr, out.size(1), q.size(0));
    } else {
      score_candidates<<<dim3((out.size(1) + 127) / 128, q.size(0)), 128, 512, stream(q)>>>(
          bf(q), bf(k), bf(w), Indices(blocks), Indices(lens), wide ? nullptr : bf(out),
          wide ? out.data_ptr<float>() : nullptr, out.size(1), k.size(0), blocks.stride(0),
          blocks.stride(1), size, q.size(0));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  native_shapes::dispatch_indexer(q.size(1), q.size(2), [&]<int Heads, int D>() {
    score_keys<Heads, D><<<dim3((out.size(1) + 63) / 64, q.size(0)), 128, 0, stream(q)>>>(
        bf(q), bf(k), bf(w), size ? Indices(blocks) : Indices(), size ? Indices(lens) : Indices(),
        wide ? nullptr : bf(out), wide ? out.data_ptr<float>() : nullptr, out.size(1), k.size(0),
        size ? blocks.stride(0) : 0, size ? blocks.stride(1) : 0, size);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__global__ void scale_logits(float* logits, const float* scale, int count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float x = logits[i];
  // Triton lowers the positive branch to div.full.f32.
  logits[i] = x < 0.f ? x * scale[i] : __fdividef(x, scale[i]);
}

template<class T>
__global__ void mask_logits(T* logits, const int* mask, I columns, I words, I count) {
  const I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const I col = i % columns;
  if (col / 32 < words && !(mask[i / columns * words + col / 32] & (1u << (col % 32))))
    logits[i] = T(-CUDART_INF_F);
}
}  // namespace

void apply_scaling_penalties(Tensor& logits, const Tensor& scaling) {
  const c10::cuda::CUDAGuard guard(logits.device());
  scale_logits<<<(logits.numel() + 255) / 256, 256, 0, stream(logits)>>>(
      logits.data_ptr<float>(), scaling.data_ptr<float>(), logits.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void apply_token_mask(Tensor& logits, const Tensor& mask) {
  auto launch = [&]<class T>() {
    mask_logits<<<(logits.numel() + 255) / 256, 256, 0, stream(logits)>>>(
        logits.data_ptr<T>(), mask.data_ptr<int>(), logits.size(1), mask.size(1), logits.numel());
  };
  if (logits.scalar_type() == at::kFloat) launch.template operator()<float>();
  else if (logits.scalar_type() == at::kHalf) launch.template operator()<at::Half>();
  else launch.template operator()<at::BFloat16>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
