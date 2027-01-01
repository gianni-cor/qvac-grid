#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
__global__ void draft_block(const I* bonus, const I* prefix, const I* req, const int* table, I* ids, I* pos,
                            I* loc, I mask, int bs, int ps, int rs, int stride, int width, int rows,
                            int size) {
  const I b = blockIdx.x, r = req[b * rs];
  for (int j = threadIdx.x; j < size; j += blockDim.x) {
    const I i = b * size + j, p = prefix[b * ps] + j;
    ids[i] = j == 0 ? bonus[b * bs] : mask;
    pos[i] = p;
    loc[i] = r >= 0 && r < rows && p >= 0 && p < width ? table[r * stride + p] : 0;
  }
}
__global__ void accept_draft(const I* x, const I* y, int* accepted, int* committed, I* bonus, I* output,
                             const I* prefix, I* next, int stride, int width, int y_width) {
  const I b = blockIdx.x;
  int matched = 0;
  while (matched + 1 < width && x[b * width + matched + 1] == y[b * y_width + matched]) ++matched;
  const I token = y[b * y_width + matched];
  if (!threadIdx.x) {
    accepted[b] = matched;
    committed[b] = matched + 1;
    bonus[b] = token;
    next[b] = prefix[b * stride] + matched + 1;
  }
  for (int j = threadIdx.x; j < width; j += blockDim.x)
    output[b * width + j] = j == matched ? token : (j + 1 < width ? x[b * width + j + 1] : 0);
}
__global__ void grouped_conv(const BF* x, const BF* delta, const BF* base, BF* out, int width, I xs, I ds,
                             I ts, I bs, I os, int block, int group, int taps) {
  const I row = blockIdx.x;
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j >= width) return;
  float y = 0;
  for (int t = 0; t < taps && t <= row % block; ++t) {
    float a = float(base[t * bs + j]) + float(delta[row * ds + t * ts + j / group]);
    y = fmaf(a, float(x[(row - t) * xs + j]), y);
  }
  out[row * os + j] = BF(y);
}
__global__ void walk(const float* scores, const I* ids, const float* uniforms, const float* temp,
                     const bool* greedy, I* chosen, float* prob, int slots, int k) {
  const I b = blockIdx.x;
  int prev = 0, lane = threadIdx.x;
  for (int slot = 0; slot < slots; ++slot) {
    const I i = b * slots + slot;
    float val = lane < k ? scores[(i * k + prev) * k + lane] : -CUDART_INF_F;
    if (!greedy[b]) val /= temp[b];
    float peak = val;
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float p;
    if (greedy[b]) {
      const auto nan = __ballot_sync(0xffffffff, isnan(val));
      const auto hit = __ballot_sync(0xffffffff, val == peak);
      prev = __ffs(nan ? nan : hit) - 1;
      p = float(lane == prev);
    } else {
      float e = __expf(val - peak);
      p = e / warp_sum(e);
      float cdf = p;
      for (int d = 1; d < 32; d *= 2) {
        float inc = __shfl_up_sync(0xffffffff, cdf, d);
        if (lane >= d) cdf += inc;
      }
      prev = min(k - 1, __popc(__ballot_sync(0xffffffff, lane < k && uniforms[i] >= cdf)));
    }
    if (lane < k) prob[i * k + lane] = p;
    if (lane == 0) chosen[i] = ids[i * k + prev];
  }
}
}  // namespace

void draft_prepare(const Tensor& bonus, const Tensor& prefix, const Tensor& req, const Tensor& table,
                   const Tensor& ids, const Tensor& pos, const Tensor& loc, int64_t mask) {
  const c10::cuda::CUDAGuard guard(bonus.device());
  same_device(bonus, {&ids, &pos, &loc});
  TORCH_CHECK(prefix.dim() == 1 && req.dim() == 1 && bonus.dim() == 1 && prefix.numel() >= bonus.numel() &&
              req.numel() >= bonus.numel() && ids.size(0) == bonus.numel() && ids.sizes() == loc.sizes() &&
              pos.sizes() == ids.sizes() && table.dim() == 2 && table.stride(1) == 1);
  if (!bonus.numel()) return;
  draft_block<<<bonus.numel(), 32, 0, stream(bonus)>>>(
      bonus.data_ptr<I>(), prefix.data_ptr<I>(), req.data_ptr<I>(), table.data_ptr<int>(), ids.data_ptr<I>(),
      pos.data_ptr<I>(), loc.data_ptr<I>(), mask, bonus.stride(0), prefix.stride(0), req.stride(0),
      table.stride(0), table.size(1), table.size(0), ids.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void draft_accept(const Tensor& x, const Tensor& y, const Tensor& accepted, const Tensor& committed,
                  const Tensor& bonus, const Tensor& out, const Tensor& prefix, const Tensor& next) {
  const c10::cuda::CUDAGuard guard(x.device());
  same_device(x, {&x, &y, &accepted, &committed, &bonus, &out, &next});
  const auto n = x.size(0);
  TORCH_CHECK(x.size(1) > 0 && y.size(0) == n && y.size(1) >= x.size(1) && out.sizes() == x.sizes() &&
              prefix.numel() >= n && next.numel() >= n && accepted.numel() >= n && committed.numel() >= n &&
              bonus.numel() >= n);
  if (!n) return;
  accept_draft<<<n, 32, 0, stream(x)>>>(x.data_ptr<I>(), y.data_ptr<I>(), accepted.data_ptr<int>(),
                                        committed.data_ptr<int>(), bonus.data_ptr<I>(), out.data_ptr<I>(),
                                        prefix.data_ptr<I>(), next.data_ptr<I>(), prefix.stride(0), x.size(1),
                                        y.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void draft_conv(const Tensor& x, const Tensor& delta, const Tensor& base, const Tensor& out, int block,
                int group, int taps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(out.sizes() == x.sizes() && out.stride(1) == 1 && block > 0 && group > 0 && taps > 0);
  if (!x.numel()) return;
  grouped_conv<<<dim3(x.size(0), (x.size(1) + 255) / 256), 256, 0, stream(x)>>>(
      bf(x), bf(delta), bf(base), bf(out), x.size(1), x.stride(0), delta.stride(0), delta.stride(1),
      base.stride(0), out.stride(0), block, group, taps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void draft_walk(const Tensor& scores, const Tensor& ids, const Tensor& uniforms, const Tensor& temp,
                const Tensor& greedy, const Tensor& chosen, const Tensor& prob) {
  const c10::cuda::CUDAGuard guard(ids.device());
  same_device(ids, {&scores, &ids, &uniforms, &temp, &greedy, &chosen, &prob});
  TORCH_CHECK(ids.size(2) > 0 && ids.size(2) <= 32);
  if (!ids.size(0)) return;
  walk<<<ids.size(0), 32, 0, stream(ids)>>>(
      scores.data_ptr<float>(), ids.data_ptr<I>(), uniforms.data_ptr<float>(), temp.data_ptr<float>(),
      greedy.data_ptr<bool>(), chosen.data_ptr<I>(), prob.data_ptr<float>(), ids.size(1), ids.size(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
