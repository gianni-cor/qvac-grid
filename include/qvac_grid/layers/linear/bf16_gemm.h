#pragma once

#include <ATen/ATen.h>
#include <memory>
#include <optional>

namespace qvac_grid {
class PackageKernels;

// Pad only the row dimension of a no-split-K projection. Consumers must
// discard extra output rows before normalization, routing or cache writes.
at::Tensor ordered_bf16_input(const at::Tensor& input, std::int64_t output_width);

// UnquantizedLinearMethod's default SM10x CuTe DSL dispatch. Selection and
// tactics come from the runner in the compile sidecar.
class Bf16GemmDispatcher final {
 public:
  static std::shared_ptr<Bf16GemmDispatcher> create(
      const PackageKernels*, const at::Device&, at::ScalarType);
  ~Bf16GemmDispatcher();
  at::Tensor apply(const at::Tensor& x, const at::Tensor& weight,
                   const std::optional<at::Tensor>& bias) const;
 private:
  explicit Bf16GemmDispatcher(const PackageKernels&);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace qvac_grid
