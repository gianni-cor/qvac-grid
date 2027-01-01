#pragma once
// Chunked KDA prefill for safe gates. Match the four 16-row submatrices
// of the upstream 64-row solve before rounding the recurrent update.
namespace kda_chunk {
using U = unsigned;
__device__ U pairbf(float x, float y) {
  auto a = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<U*>(&a);
}
__device__ U movt(U x) {
  U y;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ void mm(float* c, U a, U b, U d, U e, U f, U g) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a), "r"(b), "r"(d), "r"(e), "r"(f), "r"(g));
}
__device__ U read2(const BF* x) { return *reinterpret_cast<const U*>(x); }
__device__ void put2(BF* x, float a, float b) { *reinterpret_cast<U*>(x) = pairbf(a, b); }

struct Scratch {
  float g[64][132], beta[64], inv[64][68];
  union {
    float work[3][16][20];
    BF a[64][72];
  };
  BF q[64][136], k[64][136];
  // K K^T is dead after the solve. Reuse its storage for scaled
  // values so that two preparation blocks fit per SM on Hopper.
  union {
    float kk[64][68];
    BF v[64][136];
  };
};
struct Chunk {
  uint4 q[4][8][32], w[4][8][32], kt[4][8][32];
  BF u[64][128], att[64][64];
  float decay[128];
};
__device__ U tf(float x) {
  // The reference passes the high TF32 mantissa bits to MMA directly.
  return __float_as_uint(x);
}
__device__ float power(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ void tfmm(float* c, float a, float b, float d, float e, float f, float g) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(tf(a)), "r"(tf(b)), "r"(tf(d)), "r"(tf(e)), "r"(tf(f)), "r"(tf(g)));
}
template <int A, int B>
__device__ void product(float* d, float (*x)[A], float (*y)[B], int c) {
  const int l = threadIdx.x % 32, r = l / 4;
#pragma unroll
  for (int j = 0; j < 16; j += 8) {
    int k = j + l % 4;
    tfmm(d, x[r][k], x[r + 8][k], x[r][k + 4], x[r + 8][k + 4], y[k][r + c], y[k + 4][r + c]);
  }
}
template <int Width>
__device__ void save4(float (*x)[Width], float* d, int c, float scale) {
  int r = threadIdx.x % 32 / 4;
  c += 2 * (threadIdx.x % 4);
#pragma unroll
  for (int i = 0; i < 4; i++) x[r + 8 * (i / 2)][c + i % 2] = scale * d[i];
}
// Short logical chunks use the same zero padding as the last partial tile.
// Keep the solve and scratch layout fixed at four 16-row submatrices.
template<int Tokens>
__global__ void prepare(StateStep p, Chunk* chunks, int n) {
  static_assert(Tokens == 16 || Tokens == 32 || Tokens == 64);
  int h = blockIdx.y, t = threadIdx.x, l = t % 32, w = t / 32, r = l / 4, c = 2 * (l % 4);
  // Reserve one extra chunk per sequence boundary for ragged and
  // empty sequences, without copying offsets back to the CPU.
  int lo = 0, hi = n;
  while (lo + 1 < hi) {
    int mid = (lo + hi) / 2;
    if (p.offsets[mid] / Tokens + mid <= int(blockIdx.x))
      lo = mid;
    else
      hi = mid;
  }
  int first = p.offsets[lo], last = p.offsets[lo + 1];
  int base = first + Tokens * (int(blockIdx.x) - first / Tokens - lo);
  if (first < 0 || last > p.tokens || base >= last) return;
  if constexpr (Tokens < 64) last = min(last, base + Tokens);
  auto& dst = chunks[h * gridDim.x + blockIdx.x];
  extern __shared__ __align__(16) unsigned char storage[];
  auto& s = *reinterpret_cast<Scratch*>(storage);
  const int d = t % 128, start = (t / 128) * 16;
  float scale = __expf(p.al[h]), bias = p.dt[h * 128 + d];
  // Inclusive eight-row scans and serial carries between warp groups.
#pragma unroll
  for (int z = 0; z < 16; z += 8) {
    float vals[8];
#pragma unroll
    for (int y = 0; y < 8; y++) {
      int j = start + z + y;
      vals[y] =
          base + j < last
              ? __fdividef(1.f, 1.f + __expf(-scale * (float(p.a[(base + j) * p.sa + h * 128 + d]) + bias)))
              : 0.f;
    }
#pragma unroll
    for (int y = 7; y > 0; y--) vals[y] = fmaf(p.lower, vals[y], __fmul_rn(p.lower, vals[y - 1]));
    vals[0] = __fmul_rn(p.lower, vals[0]);
#pragma unroll
    for (int offset = 2; offset < 8; offset *= 2)
#pragma unroll
      for (int y = 7; y >= offset; y--) vals[y] += vals[y - offset];
#pragma unroll
    for (int y = 0; y < 8; y++) s.g[start + z + y][d] = vals[y];
  }
  __syncthreads();
  float before = 0;
  for (int j = 7; j < start; j += 8) before += s.g[j][d];
  float mid = before + s.g[start + 7][d];
  __syncthreads();
#pragma unroll
  for (int j = start; j < start + 16; j++)
    s.g[j][d] = (s.g[j][d] + (j < start + 8 ? before : mid)) * 1.44269504f;
  for (int j = t / 16; j < 64; j += 32) {
    int token = min(last - 1, base + j);
    float beta = base + j < last ? 1.f / (1.f + expf(-float(p.beta[token * p.sb + h]))) : 0.f;
    if (t % 16 == 0) s.beta[j] = beta;
    int col = 8 * (t % 16), idx = h * 128 + col;
    auto norm = [&](const BF* v, BF* out) {
      float vals[8];
#pragma unroll
      for (int i = 0; i < 8; i++) vals[i] = base + j < last ? float(v[i]) : 0.f;
      auto two = [&](int i) { return fmaf(vals[i], vals[i], vals[i + 1] * vals[i + 1]); };
      float ss = (two(0) + two(2)) + (two(4) + two(6));
#pragma unroll
      for (int k = 8; k; k /= 2) ss += __shfl_xor_sync(0xffffffff, ss, k);
      float den;
      asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(den) : "f"(ss + 1.e-6f));
#pragma unroll
      for (int i = 0; i < 8; i++) out[i] = BF(__fdividef(vals[i], den));
    };
    norm(p.q + token * p.sq + idx, &s.q[j][col]);
    norm(p.key + token * p.sk + idx, &s.k[j][col]);
  }
  __syncthreads();
  constexpr float alpha = 0.08838834765f;
  // One warp per pair of 16-row blocks. The diagonal uses TF32.
  // Causal off-diagonals use BF16 operands with the current row
  // block's first log gate as their common origin.
  int a = (w / 4) * 16, b = (w % 4) * 16;
#pragma unroll
  for (int j = 0; j < 16; j += 8) {
    float qk[4] = {}, kk[4] = {};
    if (a == b) {
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        float av[4], kv[4], bv[2];
#pragma unroll
        for (int z = 0; z < 2; z++) {
          // Each diagonal TF32 dot consumes even columns then odd
          // columns within a 16-wide group. The inverse uses contiguous
          // groups instead. Reordering either changes the FP32 sum.
          int col = (k / 16) * 16 + (k / 8) % 2 + 2 * (l % 4 + 4 * z);
          float anchor = s.g[a + 8][col];
          bv[z] = float(s.k[b + j + r][col]) * power(anchor - s.g[b + j + r][col]);
#pragma unroll
          for (int u = 0; u < 2; u++) {
            int y = a + r + 8 * u;
            float e = power(s.g[y][col] - anchor);
            av[2 * z + u] = float(s.q[y][col]) * e;
            kv[2 * z + u] = float(s.k[y][col]) * e;
          }
        }
        tfmm(qk, av[0], av[1], av[2], av[3], bv[0], bv[1]);
        tfmm(kk, kv[0], kv[1], kv[2], kv[3], bv[0], bv[1]);
      }
    } else if (a > b) {
#pragma unroll 2
      for (int k = 0; k < 128; k += 16) {
        U av[4], kv[4], bv[2];
#pragma unroll
        for (int z = 0; z < 2; z++) {
          int col = k + c + 8 * z;
          auto scaled = [&](BF(*mat)[136], int y, float sign) {
            auto f = [&](int i) { return float(mat[y][i]) * power(sign * (s.g[y][i] - s.g[a][i])); };
            return pairbf(f(col), f(col + 1));
          };
          bv[z] = scaled(s.k, b + j + r, -1);
#pragma unroll
          for (int u = 0; u < 2; u++) {
            av[2 * z + u] = scaled(s.q, a + r + 8 * u, 1);
            kv[2 * z + u] = scaled(s.k, a + r + 8 * u, 1);
          }
        }
        mm(qk, av[0], av[1], av[2], av[3], bv[0], bv[1]);
        mm(kk, kv[0], kv[1], kv[2], kv[3], bv[0], bv[1]);
      }
    }
#pragma unroll
    for (int z = 0; z < 4; z++) {
      int y = a + r + 8 * (z / 2), x = b + j + c + z % 2;
      dst.att[y][x] = BF(y >= x ? qk[z] * alpha : 0.f);
      s.kk[y][x] = y > x ? kk[z] * s.beta[y] : 0.f;
      s.inv[y][x] = 0.f;
    }
  }
  __syncthreads();
  // Solve the diagonal blocks by forward substitution. Preserve
  // the eight-lane reduction tree and the order of the fused multiply-add.
  if (t < 64) {
    float values[16] = {};
    int i = t % 16, offset = t - i;
#pragma unroll
    for (int y = 0; y < 16; y++) {
      float terms[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        auto value = [&](int j) { return j > i && j < y ? values[j] : 0.f; };
        auto at = [&](int j) { return -s.kk[offset + y][offset + j]; };
        terms[k] = fmaf(value(k), at(k), __fmul_rn(value(k + 8), at(k + 8)));
      }
#pragma unroll
      for (int step = 4; step; step /= 2)
#pragma unroll
        for (int k = 0; k < step; k++) terms[k] += terms[k + step];
      values[y] = y == i ? 1.f : terms[0] - s.kk[offset + y][t];
      s.inv[offset + y][t] = values[y];
    }
  }
  __syncthreads();
  // Merge successively more distant sub-diagonals of the inverse.
#pragma unroll
  for (int gap = 1; gap < 4; gap++) {
    if (w < 2 * (4 - gap)) {
      int i = 16 * (w / 2 + gap), j = 16 * (w / 2), x = 8 * (w % 2);
      auto work = s.work[w / 2];
      float v[4] = {};
      if (gap == 1)
        product(v, reinterpret_cast<float (*)[68]>(&s.inv[i][i]),
                reinterpret_cast<float (*)[68]>(&s.kk[i][j]), x);
      else {
#pragma unroll
        for (int k = 0; k < gap; k++) {
          product(v, reinterpret_cast<float (*)[68]>(&s.kk[i][j + 16 * k]),
                  reinterpret_cast<float (*)[68]>(&s.inv[j + 16 * k][j]), x);
        }
      }
      save4(work, v, x, 1.f);
    }
    __syncthreads();
    if (w < 2 * (4 - gap)) {
      int i = 16 * (w / 2 + gap), j = 16 * (w / 2), x = 8 * (w % 2);
      float y[4] = {};
      if (gap == 1)
        product(y, s.work[w / 2], reinterpret_cast<float (*)[68]>(&s.inv[j][j]), x);
      else
        product(y, reinterpret_cast<float (*)[68]>(&s.inv[i][i]), s.work[w / 2], x);
      save4(reinterpret_cast<float (*)[68]>(&s.inv[i][j]), y, x, -1.f);
    }
    __syncthreads();
  }
  // Reuse the gate tile for the transposed, decayed keys after
  // every warp has read the chunk boundary.
  float end_gate = s.g[63][d];
  if (t < 128) dst.decay[t] = power(end_gate);
  __syncthreads();
#pragma unroll
  for (int j = start; j < start + 16; j++) {
    float q = float(s.q[j][d]), k = float(s.k[j][d]), gate = s.g[j][d];
    s.q[j][d] = BF(float(BF(q * alpha)) * power(gate));
    s.k[j][d] = BF(k * s.beta[j] * power(gate));
    s.g[j][d] = k * power(end_gate - gate);
  }
  for (int j = t / 16; j < 64; j += 32) {
    int col = 8 * (t % 16), idx = h * 128 + col;
    int token = min(last - 1, base + j);
#pragma unroll
    for (int i = 0; i < 8; i++) s.v[j][col + i] = BF(float(p.v[token * p.sv + idx + i]) * s.beta[j]);
  }
  for (int j = t; j < 4096; j += 512) s.a[j / 64][j % 64] = BF(s.inv[j / 64][j % 64]);
  __syncthreads();
  // Each warp computes four 16x8 output tiles from the merged inverse.
#pragma unroll 1
  for (int j = 0; j < 4; j++) {
    int y = 16 * j, x = w * 8;
    float u[4] = {}, v[4] = {};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      auto apply = [&](BF(*mat)[136], float* out) {
        mm(out, read2(&s.a[y + r][k + c]), read2(&s.a[y + r + 8][k + c]), read2(&s.a[y + r][k + c + 8]),
           read2(&s.a[y + r + 8][k + c + 8]), movt(read2(&mat[k + r][x + c])),
           movt(read2(&mat[k + r + 8][x + c])));
      };
      apply(s.v, u);
      apply(s.k, v);
    }
    put2(&dst.u[y + r][x + c], u[0], u[1]);
    put2(&dst.u[y + r + 8][x + c], u[2], u[3]);
    int idx = 2 * (w % 2);
    auto& vec = dst.w[j][w / 2][l];
    if (idx == 0) {
      vec.x = pairbf(v[0], v[1]);
      vec.y = pairbf(v[2], v[3]);
    } else {
      vec.z = pairbf(v[0], v[1]);
      vec.w = pairbf(v[2], v[3]);
    }
  }
  for (int j = w; j < 32; j += 16) {
    int i = j / 8, y = 16 * i + r, x = 16 * (j % 8) + c;
    dst.q[i][j % 8][l] = make_uint4(read2(&s.q[y][x]), read2(&s.q[y + 8][x]), read2(&s.q[y][x + 8]),
                                    read2(&s.q[y + 8][x + 8]));
    auto tr = [&](int yy, int xx) { return movt(pairbf(s.g[yy][xx], s.g[yy][xx + 1])); };
    dst.kt[i][j % 8][l] = make_uint4(tr(y, x), tr(y, x + 8), tr(y + 8, x), tr(y + 8, x + 8));
  }
}
template<int Tokens>
__global__ void run(StateStep p, Indices slots, const Chunk* chunks) {
  int l = threadIdx.x % 32, r = l / 4, c = 2 * (l % 4), h = blockIdx.y, x = blockIdx.x * 8;
  int seq = blockIdx.z, first = p.offsets[seq], last = p.offsets[seq + 1];
  if (first < 0 || first >= last || last > p.tokens) return;
  int pitch = (p.tokens + (Tokens - 1)) / Tokens + gridDim.z - 1;
  I slot = slots[seq];
  bool live = slot > 0 && slot < p.capacity;
  I base = (slot * p.heads + h) * 16384 + (x + c) * 128 + r;
  float H[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int z = 0; z < 4; z++) H[j][z] = live ? p.state[base + j * 16 + (z / 2) * 8 + (z % 2) * 128] : 0;
  // A warp owns eight value columns. Form D = U - W H, then
  // O = Q H + A D before updating H = decay H + K^T D.
  for (int t = 0; t < (last - first + (Tokens - 1)) / Tokens; t++) {
    const auto& a = chunks[h * pitch + first / Tokens + seq + t];
    float pred[4][4] = {}, out[4][4] = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      auto v = H[j];
      U h0 = movt(pairbf(v[0], v[1])), h1 = movt(pairbf(v[2], v[3]));
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto y = a.w[i][j][l], z = a.q[i][j][l];
        mm(pred[i], y.x, y.y, y.z, y.w, h0, h1);
        mm(out[i], z.x, z.y, z.z, z.w, h0, h1);
      }
    }
    U v[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        auto u =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.u[16 * i + r + 8 * j][x + c]));
        v[i][j] = movt(pairbf(u.x - pred[i][2 * j], u.y - pred[i][2 * j + 1]));
      }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int y = 16 * i + r;
#pragma unroll
      for (int j = 0; j <= i; j++) {
        int col = 16 * j + c;
        mm(out[i], read2(&a.att[y][col]), read2(&a.att[y + 8][col]), read2(&a.att[y][col + 8]),
           read2(&a.att[y + 8][col + 8]), v[j][0], v[j][1]);
      }
#pragma unroll
      for (int j = 0; j < 2; j++) {
        int token = first + Tokens * t + y + 8 * j;
        if (y + 8 * j < Tokens && token < last)
          put2(p.out + (I(token) * p.heads + h) * 128 + x + c, out[i][2 * j], out[i][2 * j + 1]);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float delta[4] = {};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto m = a.kt[i][j][l];
        mm(delta, m.x, m.y, m.z, m.w, v[i][0], v[i][1]);
      }
#pragma unroll
      for (int z = 0; z < 4; z++) H[j][z] = fmaf(H[j][z], a.decay[j * 16 + r + 8 * (z / 2)], delta[z]);
    }
  }
  if (live) {
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int z = 0; z < 4; z++) p.state[base + j * 16 + (z / 2) * 8 + (z % 2) * 128] = H[j][z];
  }
}
}  // namespace kda_chunk
