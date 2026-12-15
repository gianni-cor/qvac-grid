#pragma once

// Humming 0.1.18 (Apache-2.0) launcher on ATen tensors. Native builds
// link the CUDA specializations and their launch metadata directly.
// Legacy builds obtain the same ABI from the compile sidecar.
#include "qvac_grid/layers/moe/native_humming.h"
#include "qvac_grid/utils/json.h"

#include <ATen/core/Tensor.h>
#include <cuda.h>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid::humming {

// One object per (device, cubin path) while any holder keeps it: the
// release's global registry keyed by cubin path. A loaded module holds its
// own device copy of the code, so one per sublayer would grow device memory
// with the layer count.
template <typename T>
class SharedCubinRegistry final {
 public:
  template <typename Make>
  std::shared_ptr<const T> get(int device, const std::string& cubin, Make&& make) {
    const std::lock_guard lock(mutex_);
    auto& slot = loaded_[{device, cubin}];
    if (auto live = slot.lock()) return live;
    std::shared_ptr<const T> made = std::forward<Make>(make)();
    slot = made;
    return made;
  }

 private:
  std::mutex mutex_;
  std::map<std::pair<int, std::string>, std::weak_ptr<const T>> loaded_;
};

// A cubin module loaded on one device, unloaded with its last holder.
class LoadedCubin;

// Reads a cubin's kernel entry names and the KernelData symbols
// (csrc/launcher/elf.h CubinReader, launcher.cpp register_kernel).
struct CubinMetadata {
  std::vector<std::string> kernel_names;
  KernelData data;
};
[[nodiscard]] CubinMetadata read_cubin_metadata(const std::string& cubin_path);
// The kernel entry names alone (no KernelData symbols required).
[[nodiscard]] std::vector<std::string> cubin_kernel_names(const std::string& cubin_path);

// Selects the interval of `configs` ([min, max, ...] groups of four) that
// holds shape_m: min < shape_m <= max, a non-positive max meaning unbounded
// (launcher.cpp find_kernel_configs_target_index). Returns the interval index.
[[nodiscard]] std::size_t find_interval(const std::vector<std::int64_t>& bounds, std::int64_t shape_m);

// Optional operands of one launch (launcher.cpp launch_kernel_impl).
struct GemmOperands {
  at::Tensor a;   // activations [M, K]
  at::Tensor b;   // transformed weight
  at::Tensor bs;  // transformed weight scale
  std::optional<at::Tensor> bs2, as, as2, bzp, bias;
  std::optional<at::Tensor> c;  // output; allocated when absent
  std::optional<at::Tensor> sorted_ids, expert_ids, num_tokens_padded, expert_layout, locks;
  std::int64_t top_k = 1;
  std::int64_t valid_shape_m = 0;
};

// One humming GEMM sublayer: the kernels of every tuning interval the plan
// lists, loaded on `device`, and the weight repack kernel.
class HummingGemm final {
 public:
  // `plan`: PackageKernels::humming_plan's reply. Loads every cubin not
  // already loaded on `device` (call outside CUDA graph capture).
  HummingGemm(const json::Value& plan, int device);
  ~HummingGemm();
  HummingGemm(const HummingGemm&) = delete;
  HummingGemm& operator=(const HummingGemm&) = delete;

  // The kernel metadata of the interval valid_shape_m falls in.
  [[nodiscard]] const KernelData& kernel_data(std::int64_t valid_shape_m) const;
  // Runs the interval's kernel on the current stream of `operands.a`'s
  // device and returns C (launcher.cpp launch_kernel_impl).
  at::Tensor launch(GemmOperands operands) const;

  // The general weight repack (weight_repack_nk) of a packed int32 weight
  // [E, N, K * bits / 32] padded to the plan's shapes; returns
  // [E, K / pack_k, N * pack_k * bits / 32].
  std::pair<at::Tensor,at::Tensor> quantize_input(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, std::int64_t output_rows) const;
  void preprocess_weight(const at::Tensor& packed,const at::Tensor& delta) const;
  [[nodiscard]] at::Tensor repack_weight(const at::Tensor& packed_weight) const;

  [[nodiscard]] std::int64_t shape_n() const noexcept { return shape_n_; }
  [[nodiscard]] std::int64_t shape_k() const noexcept { return shape_k_; }
  [[nodiscard]] std::int64_t pad_shape_n() const noexcept { return pad_shape_n_; }
  [[nodiscard]] std::int64_t pad_shape_k() const noexcept { return pad_shape_k_; }
  [[nodiscard]] std::int64_t weight_scale_group_size() const noexcept { return group_size_; }
  [[nodiscard]] const std::string& layer_config() const noexcept { return layer_config_; }

 private:
  struct Kernel {
    std::int64_t min = 0, max = 0, num_sms = 0;
    std::string cubin, symbol;
    KernelData data;
    std::shared_ptr<const LoadedCubin> module;
    CUfunction function = nullptr;
  };
  [[nodiscard]] const Kernel& select(std::int64_t valid_shape_m) const;

  int device_ = 0;
  std::int64_t device_sms_ = 0;
  std::int64_t shape_n_ = 0, shape_k_ = 0, pad_shape_n_ = 0, pad_shape_k_ = 0;
  std::int64_t group_size_ = 0, weight_bits_ = 0, activation_bits_ = 0;
  std::int64_t interleave_mode_ = 3;
  std::string layer_config_;
  std::vector<std::int64_t> bounds_;
  std::vector<Kernel> kernels_;
  std::shared_ptr<const LoadedCubin> repack_module_;
  CUfunction repack_function_ = nullptr;
  struct QuantKernel {
    std::shared_ptr<const LoadedCubin> module;
    CUfunction fn=nullptr;
    std::int64_t threads,tokens,cols;
    bool tile, separate;
  };
  std::vector<QuantKernel> quant_;
  std::vector<std::int64_t> quant_bounds_;
  std::shared_ptr<const LoadedCubin> process_module_;
  CUfunction process_function_ = nullptr;
};

}  // namespace qvac_grid::humming
