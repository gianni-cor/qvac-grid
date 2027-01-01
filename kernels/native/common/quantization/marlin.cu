// NVFP4 shared projections using the pinned Marlin device kernel. See NOTICE.
#include "qvac_grid/kernels/native_moe.h"
#include "native_shapes.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <sgl_kernel/tensor.h>
#include <gemm/marlin/kernel.h>
#include "marlin_partial.cuh"

namespace qvac_grid::native_moe {
namespace {
// Keep the pinned launcher's preferred BF16 tile geometry. One stripe
// per CTA, including Marlin's intra-CTA reduction, then one FP32 buffer
// per stripe. No CTA has to wait on another CTA's lock.
template<int Rows, bool HalfTile = false>
constexpr auto projection = sglang::device::marlin::Marlin<
    __nv_bfloat16, sglang::host::kFE2M1f.id(), sglang::host::kFE4M3fn.id(),
    256, Rows, Rows == 1 ? 8 : 16, Rows == 1 ? 8 : 4, HalfTile,
    sglang::device::marlin::pipe_stages, 1, false>;

using BF = __nv_bfloat16;
// Undo Marlin's FP32 fragment layout. Each thread owns four output
// values. The last K stripe is slice zero, so sum from high K to low K.
template<bool HalfTile>
__global__ void finish_stripes(const float4* partial, BF* output, const BF* scale,
                               int m, int n, int tile_m, int tile_n, int slices) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int count = tile_m * tile_n / 4;
  const int col = blockIdx.x % (n / tile_n) * tile_n;
  const int row = blockIdx.x / (n / tile_n) * tile_m;
  const int stride = tile_n / 2;
  const int warps = tile_n / 64;
  const int fragment = blockIdx.y * blockDim.x + threadIdx.x;
  if (fragment >= count / (HalfTile ? 2 : 1)) return;
  const int f = fragment / stride;
  const int offset = (HalfTile ? 2 * f : f) * stride + fragment % stride;
  auto p = partial + (blockIdx.x * slices + slices - 1) * count + offset;
  float4 acc = *p;
#pragma unroll 8
  for (int i = 1; i < slices; ++i) {
    const auto v = p[-i * count];
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  const BF g = *scale;
  const auto store = [&](int r, int c, float value) {
    if (r < m) output[r * n + c] = __hmul(BF(value), g);
  };
  const int base = col + 64 * (warp % warps);
  if constexpr (HalfTile) {
    int r = row + 2 * (lane % 4), c = base + 16 * f + lane / 4;
    store(r, c, acc.x); store(r + 1, c, acc.y);
    store(r, c + 8, acc.z); store(r + 1, c + 8, acc.w);
  } else {
    int r = row + 16 * (f / 8) + lane / 4, c = base + 8 * (f % 8) + 2 * (lane % 4);
    store(r, c, acc.x); store(r, c + 1, acc.y);
    store(r + 8, c, acc.z); store(r + 8, c + 1, acc.w);
  }
}
}  // namespace

bool ordered_nvfp4(const Tensor& x, const Tensor& weight, const Tensor& scales,
                  const Tensor& global, const Tensor& locks, const Tensor& out,
                  const Tensor& scratch) {
  const auto m = x.size(0), k = x.size(1), n = out.size(1);
  if (x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
      k < native_shapes::thresholds().marlin_min_k || (m > 64 && m % 64)) return false;
  const int tm = std::min<int64_t>(64, (m + 15) / 16 * 16);
  const int tn = tm == 16 ? 128 : 256, tk = tm == 16 ? 128 : 64;
  if (n % tn || k % tk) return false;
  const int tiles = ((m + tm - 1) / tm) * (n / tn);
  const int kt = k / tk;
  // For full row tiles in wide projections, assign each dot product to
  // one CTA. Balancing K stripes over the SM count moves the cut points
  // when a different number of rows precedes the same request.
  const bool wide = n >= native_shapes::thresholds().marlin_max_n_exclusive;
  if (wide && m > 16 && m < 64) return false;
  const int sms = locks.numel();
  const int stripe = (tiles * kt + sms - 1) / sms;
  // A single 16-row tile keeps Marlin's regular K stripes even on wide
  // outputs. Write the partials independently to avoid waiting on locks.
  // Irregular stripes can straddle two columns and need regular Marlin.
  int slices = 1;
  if (!wide || m <= 16) {
    if (kt % stripe || kt / stripe < (wide ? 2 : native_shapes::thresholds().marlin_min_slices)) return false;
    slices = kt / stripe;
  }
  const c10::cuda::CUDAGuard guard(x.device());
  int smem;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, x.get_device()));
  auto kernel = m <= 8 ? projection<1, true> : m <= 16 ? projection<1> :
                m <= 32 ? projection<2> : m <= 48 ? projection<3> : projection<4>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  auto stream = c10::cuda::getCurrentCUDAStream();
  kernel<<<tiles * slices, 256, smem, stream>>>(
      static_cast<const int4*>(x.data_ptr()), static_cast<const int4*>(weight.data_ptr()),
      static_cast<int4*>(out.data_ptr()), static_cast<int4*>(scratch.data_ptr()),
      static_cast<const int4*>(scales.data_ptr()), static_cast<const uint16_t*>(global.data_ptr()),
      nullptr, nullptr, k / 16, m, n, k, k, locks.data_ptr<int>(), false, true, smem);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (slices == 1) return true;  // Marlin already stored the final BF16 tile.
  const dim3 grid(tiles, tm * tn / (m <= 8 ? 8 : 4) / 128);
  auto reduce = m <= 8 ? finish_stripes<true> : finish_stripes<false>;
  reduce<<<grid, 128, 0, stream>>>(static_cast<const float4*>(scratch.data_ptr()),
      static_cast<BF*>(out.data_ptr()), static_cast<const BF*>(global.data_ptr()), m, n, tm, tn, slices);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}
}  // namespace qvac_grid::native_moe
