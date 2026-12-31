// Paged and pooled DSA use the pinned selector's exact tie break (mode 2).
// The selected set alone is insufficient for repeatable sparse attention:
// arrival order changes which values land in each softmax reduction lane.
#include <tvm/ffi/function.h>
#include <deepseek_v4/topk_v2.cuh>

namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {
static_assert(impl::kDeterministic);

// The selector reserves kMaxTopK shared entries even for smaller top-k.
// A bitmap of logical IDs lets each lane compute its rank using popcounts.
// Fall back to the comparison sort if the IDs do not form a set or the
// selector used a different staging layout.
SGL_DEVICE bool order_by_bitmap(int32_t* ids, unsigned width, int value) {
  constexpr unsigned warps = kBlockSize / 32;
  static_assert(kBlockSize == 32 * 32);
  if (!__isShared(ids) || width + kBlockSize + warps > kMaxTopK) return false;
  const unsigned t = threadIdx.x;
  auto* bits = reinterpret_cast<unsigned*>(ids + width);
  auto* totals = bits + kBlockSize;
  bits[t] = 0;
  __syncthreads();
  const unsigned word = unsigned(value) >> 5, bit = 1u << (value & 31);
  bool invalid = false;
  if (t < width) invalid = word >= kBlockSize || (atomicOr(bits + word, bit) & bit);
  if (__syncthreads_or(invalid)) return false;

  const unsigned lower = t < width ? __popc(bits[word] & (bit - 1)) : 0;
  const unsigned count = __popc(bits[t]);
  // First scan the words in each warp, then scan the 32 warp totals.
  auto scan = [](unsigned n) {
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
      auto prev = __shfl_up_sync(0xffffffff, n, d);
      if ((threadIdx.x & 31) >= d) n += prev;
    }
    return n;
  };
  const auto prefix = scan(count);
  if ((t & 31) == 31) totals[t / 32] = prefix;
  __syncthreads();
  if (t < warps) {
    auto n = totals[t];
    totals[t] = scan(n) - n;
  }
  // Every lane already saved its within-word rank. Reuse the bitmap for offsets.
  bits[t] = prefix - count;
  __syncthreads();
  if (t < width) ids[totals[word / 32] + bits[word] + lower] = value;
  __syncthreads();
  return true;
}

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
    if (problem.seq_len <= kBlockSize * 32 && order_by_bitmap(ids, width, value)) {
      return kpool_expand(problem.seq_len, problem.topk, out, transform, [ids](uint32_t r) { return ids[r]; });
    }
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
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid_ordered_paged, (TopKKernel<true>::transform_paged));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid_ordered_kpool, (TopKKernel<true>::transform_kpool));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(grid_ordered_kpool_ragged, (TopKKernel<true>::transform_kpool_ragged));
}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang
