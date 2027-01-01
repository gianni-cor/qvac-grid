#pragma once

#include "../common/native_moe_utils.cuh"
#include "async_copy.cuh"

namespace qvac_grid::native_moe {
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
}  // namespace qvac_grid::native_moe
