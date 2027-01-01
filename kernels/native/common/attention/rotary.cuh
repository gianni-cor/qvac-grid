#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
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
}  // namespace qvac_grid::native_moe
