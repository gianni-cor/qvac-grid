#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
struct Windows {
  const BF* src;
  BF* dst;
  I src_layer, src_req, src_step, src_ch, src_win, dst_layer, dst_req;
  int reqs, steps, slots, channels, width;
};
__global__ void scatter_windows(Windows w, Indices ids, Indices steps, Indices tracks, Indices checkpoints,
                                int n) {
  const int row = blockIdx.x, b = row < n ? row : row - n;
  const I slot = row < n ? ids[b] : tracks[b], t = row < n ? steps[b] : checkpoints[b];
  if (slot < 0 || slot >= w.slots || b >= w.reqs || t < 0 || t >= w.steps) return;
  const I source = blockIdx.y * w.src_layer + b * w.src_req + t * w.src_step;
  const I target = blockIdx.y * w.dst_layer + slot * w.dst_req;
  for (int j = blockIdx.z * 256 + threadIdx.x; j < w.channels * w.width; j += gridDim.z * 256)
    w.dst[target + j] = w.src[source + j / w.width * w.src_ch + j % w.width * w.src_win];
}

struct ConvArgs {
  const BF* input;
  const BF* weight;
  BF* output;
  BF* state;
  BF* windows;
  I ss, sc, sw, wr, wt, wc, ww, xr, fr, fc, capacity, scratch;
  int width, channels, steps;
  const float* fp;
};
template<int Width>
__global__ void causal(ConvArgs p, Indices slots, Indices rings) {
  const I b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= p.channels) return;
  const I slot = slots[b], ring = p.windows ? rings[b] : 0;
  if (slot < 0 || slot >= p.capacity) return;
  BF* state = p.state + slot * p.ss + c * p.sc;
  float history[4];
  for (int i = 0; i < Width - 1; ++i) history[i] = float(state[i * p.sw]);
  float coeff[Width];
#pragma unroll
  for (int j = 0; j < Width; ++j)
    coeff[j] = p.fp ? p.fp[c * p.fr + j * p.fc] : float(p.weight[c * p.fr + j * p.fc]);
#pragma unroll 4
  for (int t = 0; t < p.steps; ++t) {
    const I r = b * p.steps + t;
    history[Width - 1] = float(p.input[r * p.xr + c]);
    float output = 0;
    for (int i = 0; i < Width; ++i)
      output = fmaf(history[i], coeff[i], output);
    p.output[r * p.channels + c] = BF(__fdividef(output, 1.f + __expf(-output)));
    for (int i = 0; i < Width - 1; ++i) {
      history[i] = history[i + 1];
      if (p.windows && ring >= 0 && ring < p.scratch)
        p.windows[ring * p.wr + t * p.wt + c * p.wc + i * p.ww] = BF(history[i]);
    }
  }
  // The verification path above records every speculative window.
  // Ordinary decode commits only the final history for the sequence.
  if (!p.windows) {
#pragma unroll
    for (int i = 0; i < Width - 1; ++i) state[i * p.sw] = BF(history[i]);
  }
}

// For prefill the scheduler supplies (sequence, 8-token tile) pairs.
// Only the first tile reads or writes state so tiles run independently.
__global__ void prompt_conv(ConvArgs p, const int* offsets, Indices ids, const bool* initial,
                            const int* tiles, I out_stride, I out_channel, I x_channel) {
  int row = tiles ? tiles[blockIdx.x * 2] : blockIdx.x;
  int off = 8 * (tiles ? tiles[blockIdx.x * 2 + 1] : blockIdx.y);
  int c = blockIdx.z * blockDim.x + threadIdx.x;
  if (row < 0 || c >= p.channels) return;
  int first = offsets[row], n = offsets[row + 1] - first;
  const I slot = ids[row];
  if (off >= n || slot < 0 || slot >= p.capacity) return;
  BF* s = p.state + slot * p.ss + c * p.sc;
  const BF* src = p.input + first * p.xr + c * x_channel;
  float history[4], weight[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    I idx = c * p.fr + i * p.fc;
    weight[i] = p.fp ? p.fp[idx] : float(p.weight[idx]);
  }
#pragma unroll
  for (int i = 0; i < 3; ++i)
    history[i] = off ? float(src[(off + i - 3) * p.xr]) : initial[row] ? float(s[i * p.sw]) : 0.f;
  if (!off) {
#pragma unroll
    for (int i = 0; i < 3; ++i) s[i * p.sw] = n + i >= 3 ? src[(n + i - 3) * p.xr] : BF(history[n + i]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (off + j >= n) break;
    history[3] = float(src[(off + j) * p.xr]);
    float v = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) v = fmaf(history[i], weight[i], v);
    p.output[(first + off + j) * out_stride + c * out_channel] = BF(__fdividef(v, 1.f + __expf(-v)));
#pragma unroll
    for (int i = 0; i < 3; ++i) history[i] = history[i + 1];
  }
}
}  // namespace

void conv_scatter(const Tensor& src, const Tensor& dst, const Tensor& ids, const Tensor& steps,
                  const Tensor& tracks, const Tensor& checkpoints, int n, int m) {
  const c10::cuda::CUDAGuard guard(dst.device());
  same_device(dst, {&dst, &ids, &steps, &tracks, &checkpoints});
  TORCH_CHECK(src.device() == dst.device() && src.dim() == 5 && dst.dim() == 4 &&
              src.size(0) == dst.size(0) && src.size(3) == dst.size(2) && src.size(4) == dst.size(3) &&
              ids.numel() >= n && steps.numel() >= n && tracks.numel() >= m && checkpoints.numel() >= m);
  Windows w{bf(src),          bf(dst),          src.stride(0),    src.stride(1),   src.stride(2),
            src.stride(3),    src.stride(4),    dst.stride(0),    dst.stride(1),   int(src.size(1)),
            int(src.size(2)), int(dst.size(1)), int(dst.size(2)), int(dst.size(3))};
  if (n + m == 0) return;
  scatter_windows<<<dim3(n + m, dst.size(0), (w.channels * w.width + 1023) / 1024), 256, 0, stream(dst)>>>(
      w, Indices(ids), Indices(steps), Indices(tracks), Indices(checkpoints), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kda_conv(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& slots,
              const Tensor& windows, const Tensor& scratch, const Tensor& out, int steps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.stride(1) == 1 && out.is_contiguous() && out.numel() == x.numel() && steps > 0 &&
              x.size(0) % steps == 0 && slots.numel() >= x.size(0) / steps && state.size(1) == x.size(1) &&
              state.size(2) == w.size(1) - 1 && w.size(0) == x.size(1) && w.size(1) >= 2 && w.size(1) <= 4);
  bool verify = windows.defined();
  if (verify)
    TORCH_CHECK(windows.size(1) >= steps && windows.size(2) == x.size(1) &&
                windows.size(3) >= state.size(2) && scratch.numel() >= x.size(0) / steps);
  ConvArgs p{bf(x),
             w.scalar_type() == at::kFloat ? nullptr : bf(w),
             bf(out),
             bf(state),
             verify ? bf(windows) : nullptr,
             state.stride(0),
             state.stride(1),
             state.stride(2),
             verify ? windows.stride(0) : 0,
             verify ? windows.stride(1) : 0,
             verify ? windows.stride(2) : 0,
             verify ? windows.stride(3) : 0,
             x.stride(0),
             w.stride(0),
             w.stride(1),
             state.size(0),
             verify ? windows.size(0) : 0,
             int(w.size(1)),
             int(x.size(1)),
             steps,
             w.scalar_type() == at::kFloat ? w.data_ptr<float>() : nullptr};
  if (!x.size(0)) return;
  auto kernel = p.width == 4 ? causal<4> : p.width == 3 ? causal<3> : causal<2>;
  kernel<<<dim3(x.size(0) / steps, (x.size(1) + 255) / 256), 256, 0, stream(x)>>>(
      p, Indices(slots), Indices(verify ? scratch : slots));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kda_prompt(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& ids,
                const Tensor& initial, const Tensor& offsets, const Tensor& tiles, const Tensor& out,
                int longest) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(w.size(1) == 4 && x.size(0) == w.size(0) && x.sizes() == out.sizes() &&
              state.size(1) == x.size(0) && state.size(2) == 3 && initial.numel() >= offsets.numel() - 1 &&
              ids.numel() >= offsets.numel() - 1 && ids.is_contiguous());
  if (!x.numel()) return;
  ConvArgs p{bf(x),
             w.scalar_type() == at::kFloat ? nullptr : bf(w),
             bf(out),
             bf(state),
             nullptr,
             state.stride(0),
             state.stride(1),
             state.stride(2),
             0,
             0,
             0,
             0,
             x.stride(1),
             w.stride(0),
             w.stride(1),
             state.size(0),
             0,
             4,
             int(x.size(0)),
             1,
             w.scalar_type() == at::kFloat ? w.data_ptr<float>() : nullptr};
  const dim3 grid(tiles.defined() ? tiles.size(0) : offsets.numel() - 1,
                  tiles.defined() ? 1 : (longest + 7) / 8, (x.size(0) + 255) / 256);
  prompt_conv<<<grid, 256, 0, stream(x)>>>(p, offsets.data_ptr<int>(), Indices(ids), initial.data_ptr<bool>(),
                                           tiles.defined() ? tiles.data_ptr<int>() : nullptr, out.stride(1),
                                           out.stride(0), x.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
