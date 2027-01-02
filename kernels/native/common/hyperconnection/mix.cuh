#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
__device__ float sum4(float v, int stride) {
  v += __shfl_xor_sync(0xffff, v, 2 * stride);
  return v + __shfl_xor_sync(0xffff, v, stride);
}

// Warp 0 normalizes the mixing matrix. Remaining warps compute the
// weighted residual, preserving the BF16 boundary before output scaling.
template <int Decode, int Width = 0, int Parts = 0, bool Prefetch = false>
__global__ void mix4(const float* dot, const float* sq, const BF* r, const float* scale, const float* base,
                     const BF* weight, void* input, float* post, float* combine, int h, int splits,
                     float rms_eps, float eps, float factor, int steps, bool split_sinkhorn) {
  __shared__ float values[24], pre[4], partial[8];
  const int i = threadIdx.x;
  const I t = blockIdx.x, n = gridDim.x;
  float v = 0, s = 0;
  // For short grids there are too few blocks to cover the latency of
  // fetching four residual rows and the RMS scale. Overlap those reads
  // with the independent projection reduction. Each copy is 16 bytes.
  __shared__ __align__(16) BF staged[Prefetch ? 5 * Width : 1];
  if constexpr (Prefetch) {
    static_assert(!Decode && Parts && Width > 0);
    if (i >= 32) {
#pragma unroll
      for (int j = (i - 32) * 8; j < 5 * Width; j += 256 * 8) {
        const BF* src = j < 4 * Width ? r + t * 4 * Width + j : weight + (j - 4 * Width);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     : : "r"(unsigned(__cvta_generic_to_shared(staged + j))), "l"(src) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  if constexpr (Parts) {
    // Split loads among the residual warps. Preserve split order exactly.
    __shared__ float tile[Parts][25];
    const int lane = i % 32;
    if (i < 256) {
#pragma unroll
      for (int k = i / 32; k < Parts; k += 8) {
        if (lane < 24) tile[k][lane] = dot[(k * n + t) * 24 + lane];
        if (lane == 24) tile[k][lane] = sq[k * n + t];
      }
    }
    __syncthreads();
    if (i < 32) {
#pragma unroll
      for (int k = 0; k < Parts; ++k) v += tile[k][min(i, 24)];
      s = __shfl_sync(0xffffffff, v, 24);
    }
  }
  if constexpr (Decode) {
    // Stage all decode splits concurrently. Lane 24 reduces the square sums
    // while lanes 0..23 reduce their columns in the same split order.
    __shared__ float tile[Decode][25];
    const int lane = i % 32;
#pragma unroll
    for (int k = i / 32; k < Decode; k += 8) {
      if (lane < 24) tile[k][lane] = dot[(k * n + t) * 24 + lane];
      if (lane == 24) tile[k][lane] = sq[k * n + t];
    }
    __syncthreads();
    if (i >= 32) return;
#pragma unroll
    for (int k = 0; k < Decode; ++k) v += tile[k][min(i, 24)];
    s = __shfl_sync(0xffffffff, v, 24);
  }
  if (i < 24) {
    if constexpr (!Decode && !Parts) {
      // Issue loads in groups to hide memory latency for a single active
      // request. Accumulate in split order even for decode.
      int k = 0;
      for (; k + 16 <= splits; k += 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          v += dot[((k + j) * n + t) * 24 + i];
          if (sq) s += sq[(k + j) * n + t];
        }
      }
      for (; k < splits; ++k) {
        v += dot[(k * n + t) * 24 + i];
        if (sq) s += sq[k * n + t];
      }
    }
    if (sq) {
      float variance = fmaf(s, 1.f / (4 * h), rms_eps);
      v *= Width != 0 ? rsqrtf(variance) : __fdividef(1.f, approx_sqrt(variance));
    }
    values[i] = fmaf(v, scale[min(i / 4, 2)], base[i]);
    if (i < 8) {
      const float gate = (Width != 0 || split_sinkhorn) ? 1.f / (1.f + expf(-values[i]))
                                       : __fdividef(1.f, 1.f + __expf(-values[i]));
      if (i < 4) {
        pre[i] = gate + eps;
        if (!r) static_cast<float*>(input)[t * 4 + i] = pre[i];
      } else {
        post[t * 4 + i - 4] = factor * gate;
      }
    }
  }
  if constexpr (Prefetch) asm volatile("cp.async.wait_group 0;" ::: "memory");
  if constexpr (Decode) __syncwarp();
  else __syncthreads();
  if (i < 16) {
    float v = values[i + 8];
    float peak = fmaxf(v, __shfl_xor_sync(0xffff, v, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffff, peak, 2));
    // The striped fused RMS kernel and standalone Sinkhorn use
    // CUDA expf and rounded division for each normalization.
    if (Width != 0 || split_sinkhorn) {
      v = expf(v - peak);
      v = v / sum4(v, 1) + eps;
      v /= sum4(v, 4) + eps;
      for (int k = 1; k < steps; ++k) {
        v /= sum4(v, 1) + eps;
        v /= sum4(v, 4) + eps;
      }
    } else {
      v = __expf(v - peak);
      v = fmaf(v, __fdividef(1.f, sum4(v, 1)), eps);
      v = __fdividef(v, sum4(v, 4) + eps);
      // The staged variant is dispatched only for the 20-iteration
      // Sinkhorn configuration. Preserve every normalization step.
      for (int k = 1; k < (Prefetch ? 20 : steps); ++k) {
        v = __fdividef(v, sum4(v, 1) + eps);
        v = __fdividef(v, sum4(v, 4) + eps);
      }
    }
    combine[t * 16 + i] = v;
  }
  if (!r || i < 32) return;
  const int lane = i - 32;
  BF* out = static_cast<BF*>(input) + t * h;
  // Each stripe contributes four elements per lane. Hold the rounded BF16
  // values until the warp reductions finish, avoiding an extra round trip.
  const BF* residual = Prefetch ? staged : r + t * 4 * h;
  const BF* gain = Prefetch ? staged + 4 * Width : weight;
  BF rounded[Width ? Width / 256 : 1];
  if constexpr (Width != 0) {
    static_assert(Width % 1024 == 0);
    // Each of the 1024 positions first accumulates across all stripes.
    // Preserve the reference's alternating halves, then reduce 64 lanes.
    __shared__ float squares[1024];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = lane + j * 256;
      float sum = 0;
#pragma unroll
      for (int stripe = 0; stripe < Width / 1024; ++stripe) {
        const int d = stripe * 1024 + col;
        float a = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) a = fmaf(pre[k], float(residual[k * Width + d]), a);
        sum = fmaf(a, a, sum);
        rounded[stripe * 4 + j] = BF(a);
      }
      squares[col] = sum;
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (lane < 64) {
      float sum = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sum += squares[lane * 8 + j];
        sum += squares[lane * 8 + 512 + j];
      }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      squares[lane] = sum;
      asm volatile("bar.sync 2, 64;" ::: "memory");
      sum += squares[lane ^ 32];
#pragma unroll
      for (int k = 16; k; k /= 2) sum += __shfl_xor_sync(0xffffffff, sum, k);
      if (lane == 0) partial[0] = rsqrtf(sum / Width + rms_eps);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int j = 0; j < Width / 256; j++) {
      int col = lane + 256 * j;
      out[col] = weight ? BF(float(rounded[j]) * partial[0] * float(gain[col])) : rounded[j];
    }
    return;
  }
  float ss = 0;
  for (int j = lane; j < (Width ? Width : h); j += 256) {
    float a = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) a = fmaf(pre[k], float(residual[k * h + j]), a);
    if constexpr (Width) rounded[j / 256] = BF(a);
    else out[j] = BF(a);
    ss = fmaf(a, a, ss);
  }
  if (!weight) {
    if constexpr (Width) {
#pragma unroll
      for (int j = lane; j < Width; j += 256) out[j] = rounded[j / 256];
    }
    return;
  }
  ss = warp_sum(ss);
  if (!(lane % 32)) partial[lane / 32] = ss;
  asm volatile("bar.sync 1, 256;" ::: "memory");
  ss = warp_sum(lane % 32 < 8 ? partial[lane % 32] : 0.f);
  const float inv = rsqrtf(ss / h + rms_eps);
  for (int j = lane; j < (Width ? Width : h); j += 256) {
    BF value;
    if constexpr (Width) value = rounded[j / 256];
    else value = out[j];
    out[j] = BF(float(value) * inv * float(gain[j]));
  }
}
}  // namespace

// The pre-from-previous path needs only the coefficients. Reduce K
// partitions and normalize in the same warp that runs Sinkhorn.
void mhc_stats(const Tensor& dot, const Tensor& sq, const Tensor& scale, const Tensor& base,
               const Tensor& pre, const Tensor& post, const Tensor& combine, int hidden,
               float rms_eps, float eps, int steps, bool split_sinkhorn, std::int64_t reference_rows) {
  const c10::cuda::CUDAGuard guard(dot.device());
  same_device(dot, {&dot, &sq, &scale, &base, &pre, &post, &combine});
  const auto n = post.size(0), splits = sq.size(0);
  TORCH_CHECK(n > 0 && splits > 0 && hidden > 0 && post.numel() == n * 4 &&
              pre.numel() == n * 4 && combine.numel() == n * 16 && scale.numel() == 3 &&
              base.numel() == 24 && dot.numel() == n * splits * 24 && sq.numel() == n * splits);
  bool decode = false;
  auto kernel = mix4<false>;
  native_shapes::tensor(hidden, [&]<int H>(const auto& policy, bool) {
    decode = splits == policy.decode_splits() && (reference_rows ? reference_rows : n) <= policy.decode_rows;
    if (decode) kernel = mix4<4 * H / 256>;
  });
  kernel<<<n, decode ? 256 : 32, 0, stream(dot)>>>(
      dot.data_ptr<float>(), sq.data_ptr<float>(), nullptr, scale.data_ptr<float>(), base.data_ptr<float>(),
      nullptr, pre.data_ptr<float>(), post.data_ptr<float>(), combine.data_ptr<float>(), hidden,
      splits, rms_eps, eps, 2.f, steps, split_sinkhorn);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mhc_mix(const Tensor& dot, const Tensor& sq, const Tensor& r, const Tensor& scale, const Tensor& base,
             const Tensor& weight, const Tensor& input, const Tensor& post, const Tensor& combine,
             float rms_eps, float eps, float factor, int steps) {
  const c10::cuda::CUDAGuard guard(dot.device());
  same_device(dot, {&dot, &scale, &base, &input, &post, &combine});
  const auto n = post.size(0), splits = sq.defined() ? sq.size(0) : 1;
  const auto h = r.defined() ? r.size(-1) : 0;
  TORCH_CHECK(post.numel() == n * 4 && combine.numel() == n * 16 && scale.numel() == 3 &&
              base.numel() == 24 && dot.numel() == n * splits * 24 && r.defined() == sq.defined());
  if (r.defined()) {
    same_device(dot, {&r, &sq});
    TORCH_CHECK(sq.numel() == n * splits && r.numel() == n * 4 * h && input.numel() == n * h);
  } else
    TORCH_CHECK(input.numel() == n * 4);
  if (weight.defined()) {
    same_device(dot, {&weight});
    TORCH_CHECK(weight.numel() == h);
  }
  if (!n) return;
  auto mix = mix4<false>;
#include "mix4.inc"
  mix<<<n, h ? 288 : 32, 0, stream(dot)>>>(
      dot.data_ptr<float>(), sq.defined() ? sq.data_ptr<float>() : nullptr, h ? bf(r) : nullptr,
      scale.data_ptr<float>(), base.data_ptr<float>(), weight.defined() ? bf(weight) : nullptr,
      h ? static_cast<void*>(bf(input)) : static_cast<void*>(input.data_ptr<float>()), post.data_ptr<float>(),
      combine.data_ptr<float>(), h, splits, rms_eps, eps, factor, steps, !h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
