#pragma once

#include "../native_cuda_utils.cuh"

namespace qvac_grid::native_cuda {
namespace {
__device__ float decay(float x, float log) {
  return -__expf(log) * (x <= 20.f ? logf(1.f + __expf(x)) : x);
}
__global__ void gate_values(const BF* a, const BF* b, const float* log, const BF* bias,
                            float* g, float* beta, int heads, I sa, I sb, I n) {
  I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int row = i / heads, h = i % heads;
  g[i] = decay(float(a[row * sa + h]) + float(bias[h]), log[h]);
  beta[i] = float(BF(sigmoid(float(b[row * sb + h]))));
}

// Each lane carries a feature's history through eight successive tokens.
// Only the first tile reads the old state and writes the next three entries.
struct Conv {
  BF* state;
  const BF* weight;
  const int* ids;
  I slots, batch_stride, channel_stride, step, ws, wt;
  __device__ float apply(int c, BF a, BF b, BF d, BF x) const {
    const BF* w = weight + c * ws;
    float r = float(a * w[0]);
    r += float(b * w[wt]);
    r += float(d * w[2 * wt]);
    r += float(x * w[3 * wt]);
    return __fdividef(r, 1.f + __expf(-r));
  }
};
__global__ void conv_step(Conv op, const BF* qkvz, const BF* ba, BF* mixed, BF* z,
                          BF* b, BF* a, int dim, int vdim, int heads, I qs, I bs) {
  int row = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  BF x = qkvz[row * qs + c];
  I id = op.ids[row];
  if (id >= 0 && id < op.slots) {
    BF* s = op.state + id * op.batch_stride + c * op.channel_stride;
    BF first = s[0], second = s[op.step], third = s[2 * op.step];
    mixed[row * dim + c] = BF(op.apply(c, first, second, third, x));
    s[0] = second;
    s[op.step] = third;
    s[2 * op.step] = x;
  } else {
    mixed[row * dim + c] = x;
  }
  if (c < vdim) z[row * vdim + c] = qkvz[row * qs + dim + c];
  if (c < heads) {
    b[row * heads + c] = ba[row * bs + c];
    a[row * heads + c] = ba[row * bs + heads + c];
  }
}
__global__ void conv_prompt(Conv op, const BF* x, const bool* initial, const int* starts,
                            BF* out, int dim, I xc, I xt, I oc, I ot) {
  int row = blockIdx.x, c = blockIdx.z * blockDim.x + threadIdx.x;
  int base = starts[row], n = starts[row + 1] - base, off = blockIdx.y * 8;
  I id = op.ids[row];
  if (c >= dim || off >= n || id < 0 || id >= op.slots) return;
  const BF* src = x + c * xc + base * xt;
  BF* dst = out + c * oc + base * ot;
  BF* s = op.state + id * op.batch_stride + c * op.channel_stride;
  BF h[3];
  #pragma unroll
  for (int i = 0; i < 3; ++i)
    h[i] = off ? src[(off - 3 + i) * xt] : initial[row] ? s[i * op.step] : BF(0.f);
  if (!off) {
    #pragma unroll
    for (int i = 0; i < 3; ++i)
      s[i * op.step] = n + i < 3 ? h[n + i] : src[(n - 3 + i) * xt];
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (off + i < n) {
      BF next = src[(off + i) * xt];
      dst[(off + i) * ot] = BF(op.apply(c, h[0], h[1], h[2], next));
      h[0] = h[1]; h[1] = h[2]; h[2] = next;
    }
  }
}

__global__ void pack_qkv(const BF* q, const BF* k, const BF* v, BF* qo, BF* ko, BF* vo,
                         I qs, I ks, I vs, int heads, int values, int n) {
  int r = blockIdx.x * 8 + threadIdx.x / 16, lane = threadIdx.x % 16;
  if (r >= n) return;
  using Vec = Pack<8>;
  int h = blockIdx.y;
  if (h >= 2 * heads) {
    h -= 2 * heads;
    *reinterpret_cast<Vec*>(vo + (r * values + h) * 128 + lane * 8) =
        *reinterpret_cast<const Vec*>(v + r * vs + h * 128 + lane * 8);
    return;
  }
  int start = (h % heads) * 128 + lane * 8;
  auto input = *reinterpret_cast<const Vec*>((h < heads ? q + r * qs : k + r * ks) + start);
  float x[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) x[j] = float(input.x[j]);
  float norm = root(row_energy(x) + 1.e-6f);
  Vec result;
  #pragma unroll
  for (int j = 0; j < 8; ++j) result.x[j] = BF(__fdividef(x[j], norm));
  *reinterpret_cast<Vec*>((h < heads ? qo : ko) + r * heads * 128 + start) = result;
}

__device__ float dot4(const float* x, const float* y) {
  float a = fmaf(x[0], y[0], __fmul_rn(x[1], y[1]));
  float b = fmaf(x[2], y[2], __fmul_rn(x[3], y[3]));
  return warp_sum(a + b);
}

// Packed GDN decode. Each warp owns eight independent rows of the FP32
// recurrent state. No inter-CTA ordering is needed for an update.
__global__ void recurrence(const BF* mixed, const BF* a, const BF* b,
                           const float* log, const BF* bias, float* states, const int* ids,
                           BF* out, int heads, int values, I sm, I sa, I sb, I ss, float scale) {
  int row = blockIdx.y / values, h = blockIdx.y % values;
  int i = threadIdx.x * 4, v = blockIdx.x * 8;
  BF* output = out + blockIdx.y * 128 + v;
  int slot = ids[row];
  if (slot < 0) {
    if (threadIdx.x < 8) output[threadIdx.x] = BF(0.f);
    return;
  }
  float* state = states + slot * ss + (h * 128 + v) * 128 + i;
  const BF* x = mixed + row * sm;
  int off = (h / (values / heads)) * 128 + i;
  float q[4], k[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = float(x[off + j]);
    k[j] = float(x[off + heads * 128 + j]);
  }
  float qn = root(dot4(q, q) + 1.e-6f), kn = root(dot4(k, k) + 1.e-6f);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = __fdividef(q[j], qn) * scale;
    k[j] = __fdividef(k[j], kn);
  }
  float g = __expf(decay(float(a[row * sa + h]) + float(bias[h]), log[h]));
  float beta = float(BF(sigmoid(float(b[row * sb + h]))));
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    auto* entry = reinterpret_cast<float4*>(state + r * 128);
    float4 vec = *entry;
    float z[4] = {vec.x * g, vec.y * g, vec.z * g, vec.w * g};
    float val = float(x[(2 * heads + h) * 128 + v + r]);
    float delta = (val - dot4(z, k)) * beta;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      z[j] = fmaf(delta, k[j], z[j]);
    }
    *entry = make_float4(z[0], z[1], z[2], z[3]);
    float o = dot4(z, q);
    if (!threadIdx.x) output[r] = BF(o);
  }
}

Conv conv_args(const Tensor& state, const Tensor& w, const Tensor& ids) {
  TORCH_CHECK(w.size(1) == 4 && state.size(2) >= 3 && ids.is_contiguous());
  return {bf(state), bf(w), ids.data_ptr<int>(), state.size(0), state.stride(0),
          state.stride(1), state.stride(2), w.stride(0), w.stride(1)};
}
}  // namespace

void gates(const Tensor& a, const Tensor& b, const Tensor& log, const Tensor& bias,
           const Tensor& g, const Tensor& beta) {
  if (!g.numel()) return;
  gate_values<<<tiles(g.numel(), 128), 128, 0, stream(a)>>>(bf(a), bf(b), log.data_ptr<float>(),
      bf(bias), g.data_ptr<float>(), beta.data_ptr<float>(), log.numel(), a.stride(0),
      b.stride(0), g.numel());
  check();
}
void conv_decode(const Tensor& qkvz, const Tensor& ba, const Tensor& state,
                 const Tensor& w, const Tensor& indices, const Tensor& mixed,
                 const Tensor& z, const Tensor& b, const Tensor& a) {
  if (!mixed.numel()) return;
  TORCH_CHECK(qkvz.stride(1) == 1 && ba.stride(1) == 1);
  conv_step<<<dim3(mixed.size(0), tiles(mixed.size(1), 256)), 256, 0, stream(mixed)>>>(
      conv_args(state, w, indices), bf(qkvz), bf(ba), bf(mixed), bf(z), bf(b), bf(a),
      mixed.size(1), z.size(1) * z.size(2), a.size(1), qkvz.stride(0), ba.stride(0));
  check();
}
void conv_extend(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& indices,
                 const Tensor& initial, const Tensor& starts, const Tensor& out, int longest) {
  if (!x.numel()) return;
  conv_prompt<<<dim3(starts.numel() - 1, tiles(longest, 8), tiles(x.size(0), 256)), 256, 0, stream(x)>>>(
      conv_args(state, w, indices), bf(x), initial.data_ptr<bool>(), starts.data_ptr<int>(), bf(out),
      x.size(0), x.stride(0), x.stride(1), out.stride(0), out.stride(1));
  check();
}
void prepare_qkv(const Tensor& q, const Tensor& k, const Tensor& v,
                 const Tensor& qo, const Tensor& ko, const Tensor& vo) {
  if (!q.numel()) return;
  pack_qkv<<<dim3(tiles(q.size(0), 8), 2 * q.size(1) + v.size(1)), 128, 0, stream(q)>>>(
      bf(q), bf(k), bf(v), bf(qo), bf(ko), bf(vo), q.stride(0), k.stride(0), v.stride(0),
      q.size(1), v.size(1), q.size(0));
  check();
}
void recurrent(const Tensor& mixed, const Tensor& a, const Tensor& b, const Tensor& log,
               const Tensor& bias, const Tensor& state, const Tensor& ids,
               const Tensor& out, int heads) {
  if (!mixed.numel()) return;
  TORCH_CHECK(ids.is_contiguous() && state.is_contiguous() && log.numel() % heads == 0);
  recurrence<<<dim3(16, mixed.size(0) * log.numel()), 32, 0, stream(mixed)>>>(
      bf(mixed), bf(a), bf(b), log.data_ptr<float>(), bf(bias), state.data_ptr<float>(),
      ids.data_ptr<int>(), bf(out), heads, log.numel(), mixed.stride(0), a.stride(0), b.stride(0),
      state.stride(0), 1.f / std::sqrt(128.f));
  check();
}
}  // namespace qvac_grid::native_cuda
