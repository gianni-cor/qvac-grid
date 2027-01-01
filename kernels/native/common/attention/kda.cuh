#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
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
}  // namespace qvac_grid::native_moe
