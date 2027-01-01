#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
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
}  // namespace qvac_grid::native_moe
