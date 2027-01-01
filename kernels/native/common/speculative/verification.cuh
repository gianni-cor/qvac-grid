#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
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
}  // namespace qvac_grid::native_moe
