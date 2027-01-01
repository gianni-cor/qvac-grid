#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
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
}  // namespace qvac_grid::native_moe
