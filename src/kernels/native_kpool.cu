// Pooled DSA uses the pinned selector's exact tie break (mode 2).
// The selected set alone is insufficient for repeatable sparse attention:
// arrival order changes which values land in each softmax reduction lane.
#include <tvm/ffi/function.h>
#include <deepseek_v4/topk_v2.cuh>

namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {
static_assert(impl::kDeterministic);

// Staged logical pool IDs are in CTA-local shared memory. Sort before
// mapping them to physical KV pages, which may change between requests.
// Each warp finishes the last five passes of a bitonic merge in registers.
template <>
SGL_DEVICE void paged_transform<TopKMode::KPOOL>(
    const TopKProblem& problem, int32_t* out, const PageTransform& transform) {
  auto* ids = problem.out;
  const unsigned lane = threadIdx.x;
  constexpr unsigned width = 512;
  static_assert(kBlockSize >= width);
  if (problem.topk == width) {
    int value = lane < width ? ids[lane] : INT_MAX;
#pragma unroll
    for (unsigned span = 2; span <= width; span *= 2) {
#pragma unroll
      for (unsigned stride = span / 2; stride; stride /= 2) {
        int peer;
        if (stride >= 32) {
          __syncthreads();
          if (lane < width) ids[lane] = value;
          __syncthreads();
          peer = lane < width ? ids[lane ^ stride] : INT_MAX;
        } else {
          peer = __shfl_xor_sync(0xffffffff, value, stride);
        }
        const bool smaller = ((lane & stride) == 0) == ((lane & span) == 0);
        value = smaller ? min(value, peer) : max(value, peer);
      }
    }
    __syncthreads();
    if (lane < width) ids[lane] = value;
    __syncthreads();
  }
  kpool_expand(problem.seq_len, problem.topk, out, transform, [ids](uint32_t r) { return ids[r]; });
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid_ordered_kpool, (TopKKernel<true>::transform_kpool));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid_ordered_kpool_ragged, (TopKKernel<true>::transform_kpool_ragged));
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
