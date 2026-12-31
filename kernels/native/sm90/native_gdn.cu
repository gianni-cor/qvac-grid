#include "native_shapes.h"
#include "qvac_grid/kernels/native_gdn.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

#include "flashinfer/flat/prefill/prefill_kernel_delta_rule_sm90.cuh"

namespace qvac_grid::native_cuda {
namespace {
template<bool Checkpoint>
void launch(cudaStream_t stream, const GdnPrefill& a) {
  using BF = __nv_bfloat16;
  constexpr int dim = native_shapes::gdn_head_dim;
  // Grouped value heads, both gates present and input state supplied.
  flat::launch_delta_rule_prefill_kernel_gbai<true, true, true, true, Checkpoint,
      cutlass::arch::Sm90, BF, BF, float>(
      stream, static_cast<BF*>(a.output), a.state, static_cast<const BF*>(a.q),
      static_cast<const BF*>(a.k), static_cast<const BF*>(a.v), a.initial,
      a.alpha, a.beta, a.offsets, a.workspace, a.batch, a.heads, a.heads, a.values,
      a.values, dim, a.tokens, 1.f / std::sqrt(float(dim)), a.sms,
      a.checkpoints, a.checkpoint_starts, a.checkpoint_period, a.context_parallel, a.checkpoint_blocks);
}
}  // namespace

void gdn_prefill(cudaStream_t stream, const GdnPrefill& args) {
  if (args.checkpoints) launch<true>(stream, args);
  else launch<false>(stream, args);
}
}  // namespace qvac_grid::native_cuda
