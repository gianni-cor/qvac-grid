#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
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
  const int vector_rows = policy ? policy->vector_min_rows : native_shapes::thresholds().mhc_vector_min_rows;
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

void mhc_dot(const Tensor& r, const Tensor& fn, const Tensor& partial, const Tensor& square,
             std::int64_t reference_rows) {
  const c10::cuda::CUDAGuard guard(r.device());
  same_device(r, {&r, &fn, &partial, &square});
  const auto n = r.size(0), width = 4 * r.size(-1), splits = square.size(0);
  TORCH_CHECK(splits > 0 && width <= 8192 * splits && n > 0 && r.numel() == n * width &&
              fn.numel() == width * 24 && partial.numel() == n * 24 * splits && square.numel() == n * splits);
  bool launched = false;
  native_shapes::tensor(r.size(-1), [&]<int H>(const auto& policy, bool) {
    // Each CTA owns 16 rows. The number of independent tiles can grow
    // without changing the K reduction of an individual request.
    if (splits != policy.decode_splits() || (reference_rows ? reference_rows : n) > policy.decode_rows) return;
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
}  // namespace qvac_grid::native_moe
