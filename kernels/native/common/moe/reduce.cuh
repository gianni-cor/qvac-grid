#pragma once

#include "../native_moe_utils.cuh"

namespace qvac_grid::native_moe {
namespace {
// Packed maps hold physical rows. Indexed maps hold expert IDs and the
// physical row is the slot itself. Invalid routes must never read down.
template <bool Packed, bool Shared>
__global__ void weighted_rows(const BF* down, const int* routes, const float* weights, BF* out,
                              const BF* shared, float scale, int width, int k, I rows) {
  const I t = blockIdx.x;
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j >= width) return;
  float acc = 0;
  for (I slot = t * k; slot < (t + 1) * k; ++slot) {
    const int route = routes[slot];
    if (route < 0) continue;
    const I src = Packed ? route : slot;
    if (src >= rows) continue;
    const float w = Packed ? weights[slot] : weights[slot] * scale;
    acc = fmaf(float(down[src * width + j]), w, acc);
  }
  const I idx = t * width + j;
  BF rounded = BF(Packed ? acc * scale : acc);
  if constexpr (Shared) rounded = BF(float(rounded) + float(shared[idx]));
  out[idx] = rounded;
}

// Keep all 16-byte pieces of a routed row close in launch order. This
// matters when sampling unrelated rows from a large packed tensor.

template <bool Packed, bool Shared, int K>
__global__ void weighted_vectors(const Values8* down, const int* routes, const float* weights,
                                 Values8* out, const Values8* shared, float scale, int stride, I rows) {
  const int tiles = (stride + 127) / 128;
  const I t = blockIdx.x / tiles;
  const int j = (blockIdx.x % tiles) * 128 + threadIdx.x;
  if (j >= stride) return;
  float acc[8] = {};
#pragma unroll
  for (int i = 0; i < K; ++i) {
    const I slot = t * K + i;
    const int route = routes[slot];
    const I src = Packed ? route : slot;
    if (route < 0 || src >= rows) continue;
    const auto v = down[src * stride + j];
    const float gain = Packed ? weights[slot] : weights[slot] * scale;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(float(v.v[e]), gain, acc[e]);
  }
  const I idx = t * stride + j;
  Values8 result, side;
  if constexpr (Shared) side = shared[idx];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    BF value = BF(Packed ? acc[i] * scale : acc[i]);
    if constexpr (Shared) value = BF(float(value) + float(side.v[i]));
    result.v[i] = value;
  }
  out[idx] = result;
}
}  // namespace

void reduce_experts(const Tensor& down, const Tensor& routes, const Tensor& weights, const Tensor& out,
                    float scale, bool packed, const Tensor& shared) {
  const c10::cuda::CUDAGuard guard(out.device());
  TORCH_CHECK(out.dim() == 2 && routes.dim() == 2 && weights.sizes() == routes.sizes() &&
              routes.size(0) == out.size(0) && down.size(-1) == out.size(1) &&
              (packed || down.numel() == routes.numel() * out.size(1)));
  for (auto t : {&down, &routes, &weights, &out})
    TORCH_CHECK(t->is_contiguous() && t->device() == out.device());
  if (!out.numel()) return;
  const dim3 grid(out.size(0), (out.size(1) + 255) / 256);
  auto launch = [&]<bool P, bool S>() {
    const auto* policy = native_shapes::vector_reduce(routes.size(1));
    if (policy && (P ? policy->packed : policy->indexed) &&
        out.size(1) % 8 == 0 && aligned8(down) && aligned8(out) &&
        (!S || aligned8(shared))) {
      const auto stride = out.size(1) / 8;
      native_shapes::dispatch_vector_reduce(routes.size(1), [&]<int K>() {
        weighted_vectors<P, S, K><<<out.size(0) * ((stride + 127) / 128), 128, 0, stream(out)>>>(
            reinterpret_cast<const Values8*>(bf(down)), routes.data_ptr<int>(), weights.data_ptr<float>(),
            reinterpret_cast<Values8*>(bf(out)), S ? reinterpret_cast<const Values8*>(bf(shared)) : nullptr,
            scale, stride, down.numel() / out.size(1));
      });
      return;
    }
    weighted_rows<P, S><<<grid, 256, 0, stream(out)>>>(
        bf(down), routes.data_ptr<int>(), weights.data_ptr<float>(), bf(out), S ? bf(shared) : nullptr, scale,
        out.size(1), routes.size(1), down.numel() / out.size(1));
  };
  if (shared.defined()) {
    TORCH_CHECK(packed && shared.sizes() == out.sizes() && shared.device() == out.device() &&
                shared.is_contiguous());
    launch.operator()<true, true>();
  } else if (packed)
    launch.operator()<true, false>();
  else
    launch.operator()<false, false>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace qvac_grid::native_moe
