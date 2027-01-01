#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
struct Counts {
  I data[64];
};
__global__ void send_counts(Counts values, I* dst, int n) {
  if (threadIdx.x < n) dst[threadIdx.x] = values.data[threadIdx.x];
}
template <class T>
__global__ void slice_copy(T* dest, const T* src, const I* start, const I* count, bool from, I chunk,
                           I src_rows, I dst_rows) {
  const I pos = *start;
  // Idle ranks still replay the graph. Overwrite padding on every launch
  // so an old active slot cannot leak into a later request.
  const I step = I(blockDim.x) * gridDim.x;
  const I first = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (from) {
    const I live = pos >= 0 && pos < src_rows ? min(*count, src_rows - pos) : 0;
    for (I j = first; j < dst_rows * chunk; j += step)
      dest[j] = j < live * chunk ? src[pos * chunk + j] : T{};
  } else {
    if (pos < 0 || pos >= dst_rows) return;
    const I n = min(*count, min(src_rows, dst_rows - pos)) * chunk;
    for (I j = first; j < n; j += step) dest[pos * chunk + j] = src[j];
  }
}

template <class Src, class Dst>
__global__ void write_latent(const Src* x, Dst* out, Indices loc, I n, I in_stride, I out_stride, int h) {
  const I t = blockIdx.x, row = loc[t];
  if (row <= 0 || row >= n) return;
  for (int j = threadIdx.x; j < h; j += blockDim.x) out[row * out_stride + j] = Dst(x[t * in_stride + j]);
}
__device__ F8 scale_fp8(BF x, float scale, bool tensor) {
  float v = tensor ? __fdiv_rn(float(x), float(BF(scale))) : float(x) * __fdiv_rn(1.f, scale);
  return F8(float(BF(v)));
}
__global__ void prefix_store(const BF* k, const BF* v, F8* kc, F8* vc, Indices loc, Indices commit, int width,
                             I rows, I ks, I vs, I kcs, I vcs, int h, float sk, float sv, bool tk, bool tv) {
  const I t = blockIdx.x;
  if (t % width >= commit[t / width]) return;
  const I row = loc[t];
  if (row < 0 || row >= rows) return;
  for (int j = threadIdx.x; j < h; j += blockDim.x) {
    kc[row * kcs + j] = scale_fp8(k[t * ks + j], sk, tk);
    vc[row * vcs + j] = scale_fp8(v[t * vs + j], sv, tv);
  }
}
}  // namespace

void token_counts(const Tensor& out, const int64_t* values, int n) {
  const c10::cuda::CUDAGuard guard(out.device());
  TORCH_CHECK(out.is_contiguous() && out.numel() == n);
  for (int i = 0; i < n; i += 64) {
    Counts c{};
    const int size = std::min(n - i, 64);
    for (int j = 0; j < size; ++j) {
      TORCH_CHECK(values[i + j] >= 0 && values[i + j] <= (INT64_MAX - 3) / 16);
      c.data[j] = values[i + j];
    }
    send_counts<<<1, 64, 0, stream(out)>>>(c, out.data_ptr<I>() + i, size);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_rows(const Tensor& dst, const Tensor& src, const Tensor& offset, const Tensor& count, bool from) {
  const c10::cuda::CUDAGuard guard(src.device());
  same_device(src, {&dst, &src, &offset, &count});
  TORCH_CHECK(offset.numel() == 1 && count.numel() == 1 && dst.scalar_type() == src.scalar_type() &&
              dst.sizes().slice(1) == src.sizes().slice(1));
  if (!dst.numel()) return;
  if (!src.numel()) {
    if (from) dst.zero_();
    return;
  }
  const I bytes = src.numel() / src.size(0) * src.element_size();
  auto launch = [&](auto* p) {
    using T = std::remove_pointer_t<decltype(p)>;
    const I chunk = bytes / sizeof(T);
    const I rows = from ? dst.size(0) : std::min(dst.size(0), src.size(0));
    int blocks = std::min<I>(4096, (rows * chunk + 255) / 256);
    slice_copy<<<blocks, 256, 0, stream(src)>>>(static_cast<T*>(dst.data_ptr()), p, offset.data_ptr<I>(),
                                                count.data_ptr<I>(), from, chunk, src.size(0), dst.size(0));
  };
  if ((bytes | uintptr_t(src.data_ptr()) | uintptr_t(dst.data_ptr())) % 16 == 0)
    launch(static_cast<uint4*>(src.data_ptr()));
  else
    launch(static_cast<unsigned char*>(src.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cache_latent(const Tensor& buffer, const Tensor& key, const Tensor& loc, int width) {
  const c10::cuda::CUDAGuard guard(key.device());
  same_device(key, {&loc});
  TORCH_CHECK(key.device() == buffer.device() && key.size(0) == loc.numel() && key.stride(-1) == 1 &&
              buffer.stride(-1) == 1 && buffer.stride(0) >= width && key.numel() == loc.numel() * width);
  if (!loc.numel()) return;
  auto launch = [&](auto* x, auto* out) {
    write_latent<<<loc.numel(), 256, 0, stream(key)>>>(x, out, Indices(loc), buffer.size(0), key.stride(0),
                                                       buffer.stride(0), width);
  };
  if (buffer.scalar_type() == at::kBFloat16)
    launch(bf(key), bf(buffer));
  else if (key.scalar_type() == at::kFloat)
    launch(key.data_ptr<float>(), fp8(buffer));
  else if (key.scalar_type() == at::kBFloat16)
    launch(bf(key), fp8(buffer));
  else
    launch(fp8(key), fp8(buffer));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cache_prefix(const Tensor& k, const Tensor& v, const Tensor& kc, const Tensor& vc, const Tensor& loc,
                  const Tensor& commit, int h, float sk, float sv, bool tk, bool tv) {
  const c10::cuda::CUDAGuard guard(k.device());
  same_device(k, {&k, &v, &loc, &commit});
  TORCH_CHECK(kc.device() == k.device() && vc.device() == k.device() && kc.size(0) == vc.size(0) &&
              loc.dim() == 2 && commit.numel() >= loc.size(0) && k.size(0) >= loc.numel() &&
              v.size(0) >= loc.numel() && k.stride(0) >= h && v.stride(0) >= h && kc.stride(0) >= h &&
              vc.stride(0) >= h);
  if (!loc.numel()) return;
  prefix_store<<<loc.numel(), 256, 0, stream(k)>>>(
      bf(k), bf(v), fp8(kc), fp8(vc), Indices(loc), Indices(commit), loc.size(1), kc.size(0), k.stride(0),
      v.stride(0), kc.stride(0), vc.stride(0), h, sk, sv, tk, tv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
