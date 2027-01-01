#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// A page stores packed keys followed by one padded scale row per key.
template<int D, int Rotary, int Group>
struct KeyLayout {
  static constexpr int key_bytes = D + Rotary;
  static constexpr int scale_bytes = ((D - Rotary) / Group + 7) / 8 * 8;
};
template<int key_dim, int Rotary, int scale_group>
__global__ void unpack_dsv4(const unsigned char* cache, const int* loc, BF* out, int page, I stride,
                            I pages) {
  using Layout = KeyLayout<key_dim, Rotary, scale_group>;
  constexpr int fp8_cols = key_dim - Rotary;
  constexpr int key_bytes = Layout::key_bytes, scale_bytes = Layout::scale_bytes;
  I t = blockIdx.x, id = loc[t];
  bool valid = id >= 0 && id / page < pages;
  const auto* p = cache + (valid ? id / page * stride : 0);
  I j = valid ? id % page : 0;
  for (int c = threadIdx.x; c < key_dim; c += blockDim.x) {
    BF value = BF(0.f);
    if (valid && c < fp8_cols) {
      float f = float(reinterpret_cast<const F8*>(p + key_bytes * j)[c]);
      value = BF(ldexpf(f, int(p[key_bytes * page + scale_bytes * j + c / scale_group]) - 127));
    } else if (valid)
      value = reinterpret_cast<const BF*>(p + key_bytes * j + fp8_cols)[c - fp8_cols];
    out[t * key_dim + c] = value;
  }
}
__global__ void gather_keys(const unsigned char* cache, Indices pages, Indices lens, unsigned char* k,
                            unsigned char* scale, int page, int d, I pitch, I capacity, I total) {
  int b = blockIdx.y;
  I start = 0;
  for (int i = 0; i < b; ++i) start += lens[i];
  for (I t = I(blockIdx.x) * 8 + threadIdx.x / 32; t < lens[b] && start + t < total; t += gridDim.x * 8) {
    I p = pages[b * pitch + t / page];
    if (p < 0 || p >= capacity) continue;
    const auto* src = cache + p * page * (d + 4);
    int lane = threadIdx.x % 32;
    for (int i = lane; i < d; i += 32) k[(start + t) * d + i] = src[(t % page) * d + i];
    if (lane < 4) scale[(start + t) * 4 + lane] = src[page * d + (t % page) * 4 + lane];
  }
}
__global__ void map_window(const int* table, const I* map, Indices slots, const int* lengths,
                           const int* first, const int* offsets, int* output, I stride, I rows, I capacity,
                           int window, int width) {
  I b = blockIdx.y, r = slots[b], n = lengths[b];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (first ? n : width); i += gridDim.x * blockDim.x) {
    I col = first ? first[b] + i : i < window ? n - 1 - i : -1;
    I id = r >= 0 && r < rows && col >= 0 && col < stride ? table[r * stride + col] : -1;
    output[(first ? offsets[b] : b * width) + i] = id >= 0 && id < capacity ? int(map[id]) : -1;
  }
}
__global__ void merge_window(const int* top, const int* start, const int* pos, const int* seq,
                             const int* gather, const int* base, const int* sw, int* out, int* lens, int rows,
                             int pitch, int width, int k, int ratio, int window) {
  I t = blockIdx.x;
  int b = 0, hi = rows;
  while (b + 1 < hi) {
    int m = (b + hi) / 2;
    if (start[m] - start[0] <= t)
      b = m;
    else
      hi = m;
  }
  int end = t < start[rows] - start[0] ? pos[t] + 1 : 0;
  int n = min(end / ratio, k), w = min(end, window);
  int first = sw[b] + end - w - seq[b] + gather[b];
  if (!threadIdx.x) lens[t] = n + w;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    int v = -1;
    if (j < n) {
      int id = top[t * pitch + j];
      if (id >= 0) v = base[b] + id;
    } else if (j < n + w)
      v = first + j - n;
    out[t * width + j] = v;
  }
}
}  // namespace

void dequant_page(const Tensor& cache, const Tensor& loc, const Tensor& out, int page,
                  int rotary_dim, int scale_group) {
  const auto dim = out.size(-1);
  const bool matched = native_shapes::dispatch_kv_page(dim, rotary_dim, scale_group,
      [&]<int D, int Rotary, int Group>() {
        using Layout = KeyLayout<D, Rotary, Group>;
        TORCH_CHECK(page > 0 && out.numel() == loc.numel() * D &&
                    cache.size(1) >= I(page) * (Layout::key_bytes + Layout::scale_bytes),
                    "unsupported native KV page layout");
        unpack_dsv4<D, Rotary, Group><<<loc.numel(), 256, 0, stream(cache)>>>(
            cache.data_ptr<uint8_t>(), loc.data_ptr<int>(), bf(out), page, cache.size(1), cache.size(0));
      });
  TORCH_CHECK(matched, "No native KV layout for width ", dim, ", rotary ", rotary_dim, ", group ", scale_group);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_page(const Tensor& cache, const Tensor& pages, const Tensor& lens, const Tensor& keys,
                 const Tensor& scales, int page, int longest) {
  TORCH_CHECK(lens.numel() <= 65535 && longest > 0);
  gather_keys<<<dim3((longest + 7) / 8, lens.numel()), 256, 0, stream(cache)>>>(
      cache.data_ptr<uint8_t>(), Indices(pages), Indices(lens), keys.data_ptr<uint8_t>(),
      scales.data_ptr<uint8_t>(), page, keys.size(1), pages.size(1), cache.size(0), keys.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_map(const Tensor& table, const Tensor& map, const Tensor& slots, const Tensor& lengths,
             const Tensor& first, const Tensor& offsets, const Tensor& out, int window) {
  TORCH_CHECK(lengths.numel() > 0 && lengths.numel() <= 65535);
  map_window<<<dim3(first.defined() ? 64 : 1, lengths.numel()), 256, 0, stream(table)>>>(
      table.data_ptr<int>(), map.data_ptr<I>(), Indices(slots), lengths.data_ptr<int>(),
      first.defined() ? first.data_ptr<int>() : nullptr,
      offsets.defined() ? offsets.data_ptr<int>() : nullptr, out.data_ptr<int>(), table.stride(0),
      table.size(0), map.numel(), window, out.numel() / lengths.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_combine(const Tensor& top, const Tensor& start, const Tensor& pos, const Tensor& seq,
                 const Tensor& gather, const Tensor& base, const Tensor& sw, const Tensor& out,
                 const Tensor& lens, int k, int ratio, int window) {
  merge_window<<<top.size(0), 256, 0, stream(top)>>>(
      top.data_ptr<int>(), start.data_ptr<int>(), pos.data_ptr<int>(), seq.data_ptr<int>(),
      gather.data_ptr<int>(), base.data_ptr<int>(), sw.data_ptr<int>(), out.data_ptr<int>(),
      lens.data_ptr<int>(), seq.numel(), top.stride(0), out.size(1), k, ratio, window);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
