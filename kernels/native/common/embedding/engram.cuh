#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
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
}  // namespace qvac_grid::native_moe
