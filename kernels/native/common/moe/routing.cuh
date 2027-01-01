#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// At most 64 pairs. Assign a block range to the first occurrence of
// each expert, with the inactive expert (-1) sorted to the front.
__global__ void align64(const int* ids, int* sorted, int* experts, int* count, int n, int block) {
  __shared__ int bucket[64], span[64];
  const int i = threadIdx.x;
  bucket[i] = i < n ? ids[i] : -2;
  __syncthreads();
  int rank = 0, size = 0;
  for (int j = 0; j < n; ++j) {
    const bool match = bucket[j] == bucket[i];
    rank += match && j < i;
    size += match;
  }
  span[i] = rank ? 0 : (size + block - 1) / block;
  __syncthreads();
  int first = 0, total = 0, inactive = 0;
  for (int j = 0; j < n; ++j) {
    if (bucket[j] < bucket[i]) first += span[j];
    if (bucket[j] == -1) inactive += span[j];
    total += span[j];
  }
  if (!i) {
    count[0] = total * block;
    count[1] = inactive;
  }
  for (int j = i; j < total * block; j += 64) sorted[j] = n;
  __syncthreads();
  if (i < n) {
    sorted[first * block + rank] = i;
    for (int j = 0; j < span[i]; ++j) experts[first + j] = bucket[i];
  }
}

template <class T>
__global__ void scatter_rows(const T* x, T* out, const int* map, int k, int width, I rows) {
  const I slot = blockIdx.x, dest = map[slot];
  if (dest < 0 || dest >= rows) return;
  for (int i = threadIdx.x; i < width; i += blockDim.x) out[dest * width + i] = x[slot / k * width + i];
}

template <bool Vector>
__global__ void clamped_silu(const BF* x, BF* out, int width, I stride, float limit, const int* live_rows) {
  // EP graphs allocate the worst-case route count. The last expert
  // offset is the device-side size of the initialized prefix.
  if (live_rows && int(blockIdx.x) >= *live_rows) return;
  x += stride * blockIdx.x;
  out += I(width) * blockIdx.x;
  auto apply = [limit](BF gate, BF up) {
    float g = fminf(float(gate), limit);
    float v = fmaxf(-limit, fminf(float(up), limit));
    BF activated = BF(g / (1.f + __expf(-g)));
    return BF(float(activated) * v);
  };
  if constexpr (Vector) {
    for (int i = threadIdx.x; i < width / 8; i += blockDim.x) {
      auto g = reinterpret_cast<const Values8*>(x)[i];
      auto u = reinterpret_cast<const Values8*>(x + width)[i];
      Values8 v;
#pragma unroll
      for (int j = 0; j < 8; ++j) v.v[j] = apply(g.v[j], u.v[j]);
      reinterpret_cast<Values8*>(out)[i] = v;
    }
  } else {
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[i] = apply(x[i], x[i + width]);
  }
}
}  // namespace

void align_small(const Tensor& ids, const Tensor& sorted, const Tensor& experts, const Tensor& count,
                 int block) {
  const c10::cuda::CUDAGuard guard(ids.device());
  same_device(ids, {&ids, &sorted, &experts, &count});
  TORCH_CHECK(ids.numel() <= 64 && block > 0 && count.numel() == 2 && sorted.numel() >= ids.numel() * block &&
              experts.numel() >= ids.numel());
  align64<<<1, 64, 0, stream(ids)>>>(ids.data_ptr<int>(), sorted.data_ptr<int>(), experts.data_ptr<int>(),
                                     count.data_ptr<int>(), ids.numel(), block);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute(const Tensor& x, const Tensor& out, const Tensor& map, int k) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &out, &map});
  TORCH_CHECK(k > 0 && x.dim() == 2 && out.dim() == 2 && out.size(1) == x.size(1) &&
              map.numel() == k * x.size(0));
  if (!map.numel()) return;
  if (x.size(1) % 8 == 0 && aligned8(x) && aligned8(out)) {
    scatter_rows<<<map.numel(), 128, 0, stream(x)>>>(
        reinterpret_cast<const Values8*>(bf(x)), reinterpret_cast<Values8*>(bf(out)),
        map.data_ptr<int>(), k, x.size(1) / 8, out.size(0));
  } else {
    scatter_rows<<<map.numel(), 256, 0, stream(x)>>>(bf(x), bf(out), map.data_ptr<int>(), k, x.size(1),
                                                     out.size(0));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void activate(const Tensor& x, const Tensor& out, float limit, const Tensor& live_rows) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&out});
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.size(1) == 2 * out.size(-1) &&
              x.numel() == 2 * out.numel() && limit > 0);
  if (!x.numel()) return;
  if (live_rows.defined()) TORCH_CHECK(live_rows.device() == x.device() && live_rows.numel() == 1);
  auto kernel = aligned8(x) && aligned8(out) && x.stride(0) % 8 == 0 && out.size(-1) % 8 == 0
                    ? clamped_silu<true> : clamped_silu<false>;
  kernel<<<x.size(0), 256, 0, stream(x)>>>(
      bf(x), bf(out), out.size(-1), x.stride(0), limit,
      live_rows.defined() ? live_rows.data_ptr<int>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
