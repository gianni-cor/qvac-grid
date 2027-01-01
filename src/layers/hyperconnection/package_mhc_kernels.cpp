#include "qvac_grid/kernels/kernel_entry.h"
#include "qvac_grid/kernels/native_moe.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "native_shapes.h"
#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/kernels/tensor_bridge.h"
#include <map>

namespace qvac_grid {
namespace {
class Kernels final : public MhcKernels {
 public:
  explicit Kernels(const PackageKernels& package) : package_(package), gemm_(package) {}
  MhcPreOutput pre(const at::Tensor& r, const at::Tensor& fn, const at::Tensor& scale,
      const at::Tensor& base, const at::Tensor& norm, int64_t splits,
      const MhcParams& p) const override {
    if (!r.size(0)) return {at::empty({0,p.hidden_size},r.options()),
        at::empty({0,p.hc_mult},scale.options()), at::empty({0,p.hc_mult,p.hc_mult},scale.options())};
    // Keep reduction boundaries independent of padding and graph buckets.
    if (const auto* policy = native_shapes::mhc_prenorm(p.hidden_size))
      splits = policy->splits;
    auto partials = gemm_.hc_prenorm(r.flatten(1), fn, splits);
    return mix(partials.dot, partials.square_sum, r, scale, base, norm, splits, p);
  }
  // RMSNorm after the mix without a fused norm (boundaries without mHC
  // fusions, e.g. the DSpark draft stages).
  at::Tensor norm(const at::Tensor& x, const at::Tensor& w, double eps) const override {
    return rms_norm(package_, x, w, eps);
  }
  at::Tensor post(const at::Tensor& x, const at::Tensor& r, const at::Tensor& post,
      const at::Tensor& combine, const MhcParams& p, int64_t blocks) const override {
    auto out = at::empty_like(r);
    post_into(x, r, post, combine, p, blocks, out);
    return out;
  }
  void post_into(const at::Tensor& x, const at::Tensor& r, const at::Tensor& post,
      const at::Tensor& combine, const MhcParams& p, int64_t blocks,
      const at::Tensor& out) const override {
    if (out.sizes() != r.sizes() || !out.is_contiguous() || out.scalar_type() != r.scalar_type() ||
        out.device() != r.device())
      throw std::invalid_argument("mHC post output must be a contiguous tensor shaped like the residual");
    if (!r.size(0)) return;
    native_moe::mhc_post(x, r, post, combine, out);
  }
  MhcBoundaryOutput fused(const at::Tensor& x, const at::Tensor& r,
      const at::Tensor& post, const at::Tensor& combine, const at::Tensor& fn,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      const MhcParams& p) const override {
    const auto* policy = native_shapes::mhc(p.hidden_size);
    if (!policy || r.size(0) < 1 || r.size(0) > policy->fused_rows)
      throw std::invalid_argument("Unsupported native mHC FMA width or row count");
    // A decoded token and the same token inside a verification block must
    // have identical reduction boundaries. Prefill retains its row classes.
    const bool generation = has_forward_context() && !get_forward_context().is_prefill;
    const int64_t splits = !generation && r.size(0) < policy->switch_rows
        ? policy->small_splits : policy->splits;
    const int64_t width = (2+p.hc_mult)*p.hc_mult;
    auto partial = at::empty({splits,r.size(0),width},scale.options());
    auto square = at::empty({splits,r.size(0)},scale.options());
    auto current = at::empty_like(r);
    native_moe::mhc_post_project(x, r, post, combine, fn, current, partial, square);
    return {current,mix(partial,square,current,scale,base,norm,splits,p)};
  }
 private:
  static json::Value integer(int64_t i) { return json::Value(i); }
  MhcPreOutput mix(const at::Tensor& mul, const at::Tensor& sq, const at::Tensor& r,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      int64_t splits, const MhcParams& p) const {
    // mhc_pre_big_fuse_with_norm_tilelang with the fused output norm, else
    // mhc_pre_big_fuse_tilelang (same arguments less the norm weight and its
    // eps).
    auto post = at::empty({r.size(0),p.hc_mult},scale.options());
    auto combine = at::empty({r.size(0),p.hc_mult*p.hc_mult},scale.options());
    auto input = at::empty({r.size(0),p.hidden_size},r.options());
    native_moe::mhc_mix(mul, sq, r, scale, base, norm, input, post, combine,
                        p.rms_norm_eps, p.hc_eps, p.post_mult_value, p.sinkhorn_iters);
    return {input,post,combine.view({r.size(0),p.hc_mult,p.hc_mult})};
  }
  const PackageKernels& package_;
  mutable DeepGemmAot gemm_;
};
}  // namespace
std::shared_ptr<const MhcKernels> make_package_mhc_kernels(const PackageKernels& package) {
  return std::make_shared<Kernels>(package);
}
}  // namespace qvac_grid
