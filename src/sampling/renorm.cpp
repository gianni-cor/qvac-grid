#include "qvac_grid/sampling/renorm.h"
#include "qvac_grid/kernels/kernel_call.h"
namespace qvac_grid {
at::Tensor sampling_top_k_renorm(const PackageKernels& kernels, const at::Tensor& probs,
                               const at::Tensor& ks, bool deterministic) {
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  auto sorted = std::get<0>(probs.sort(-1, true));
  auto threshold = sorted.gather(1, ks.to(at::kLong).view({-1, 1}).clamp(1, probs.size(1)) - 1);
  auto kept = probs.masked_fill(probs < threshold, 0);
  return kept / kept.sum(-1, true);
#else
  auto out = at::empty_like(probs);
  auto states = at::zeros({1024 * 1024}, probs.options().dtype(at::kByte));
  kernel_call(kernels.kernel_function("sampling", "top_k_renorm_probs"), probs.device(),
               probs, out, OwnedTensor{ks}, std::int64_t{0}, deterministic, states);
  return out;
#endif
}
at::Tensor sampling_top_p_renorm(const PackageKernels& kernels, const at::Tensor& probs,
                               const at::Tensor& ps, bool deterministic) {
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  // Keep the entire equal-probability group at the nucleus boundary.
  auto sorted = std::get<0>(probs.sort(-1, true));
  auto index = sorted.cumsum(-1).lt(ps.view({-1, 1})).sum(-1, true).clamp_max_(probs.size(1) - 1);
  auto threshold = sorted.gather(1, index);
  auto kept = probs.masked_fill((probs < threshold) & ps.view({-1, 1}).lt(1), 0);
  return kept / kept.sum(-1, true);
#else
  const auto align256 = [](std::int64_t x) { return (x + 255) / 256 * 256; };
  const auto rows = probs.size(0), vocab = probs.size(1);
  const auto buf = std::max<std::int64_t>(align256(vocab / 32), 256);
  // AIR Top-P uses uint64 histograms in deterministic mode.
  const auto hist_bytes = deterministic ? 8 : 4;
  const auto size = align256(384 * rows) + align256(hist_bytes * 2048 * rows) +
                    align256(4 * 2048 * rows) + 2 * align256(4 * buf * rows);
  auto workspace = at::empty({size}, probs.options().dtype(at::kByte));
  auto out = at::empty_like(probs);
  kernel_call(kernels.kernel_function("sampling", "top_p_renorm_probs"), probs.device(),
               probs, out, OwnedTensor{ps}, 0.0, deterministic, workspace);
  return out;
#endif
}
}  // namespace qvac_grid
