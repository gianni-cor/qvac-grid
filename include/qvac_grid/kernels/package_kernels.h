#pragma once

#include "qvac_grid/kernels/kernel_entry.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

class DeepGemmAot;

struct CompileDevice {
  int index = 0;
  int multiprocessors = 0;
};

struct CompiledFlashinferModule {
  std::string path;
  std::string sha256;
  std::string abi_kind;
  std::vector<std::string> symbols;
  bool cached = false;
  double seconds = 0.0;
};

// Runtime view of one verified package on one CUDA device. Resolve operators
// by semantic operation and entrypoint. Loaded libraries and linked CUDA
// implementations remain resident for the process.
class PackageKernels final {
 public:
  PackageKernels(std::shared_ptr<const AotKernelPackage> package,
                 int device_index);

  PackageKernels(const PackageKernels&) = delete;
  PackageKernels& operator=(const PackageKernels&) = delete;
  ~PackageKernels();

  [[nodiscard]] bool has_module(std::string_view operation) const;
  // The module for sgl-kernel JIT `id`, bare or "sgl_kernel_jit_"-prefixed
  // (see same_sgl_kernel_jit_module); empty when the package has neither.
  [[nodiscard]] std::string find_jit_module(const std::string& id) const;
  // Load the manifest-declared C10 library before resolving its schema.
  // Kept resident by this package, independently of other model operators.
  void require_c10_operator(std::string_view entrypoint) const;
  // Dynamic compilation requests fail with the missing operation name.
  [[nodiscard]] CompiledFlashinferModule flashinfer_module(std::string_view operation) const;
  // Resolve an unprefixed entrypoint with the configured module ABI.
  [[nodiscard]] grid_kernel::Entry kernel_function(std::string_view operation,
                                                std::string_view entrypoint) const;

  [[nodiscard]] grid_kernel::Entry cute_dsl_function(std::string_view operation,
                                                     const std::string& entry_json,
                                                     std::string_view entrypoint,
                                                     json::Value* metadata = nullptr) const;
  void prepare_cute_dsl(std::string_view operation,
                        const std::vector<std::string>& entries_json) const;

  [[nodiscard]] const TritonCubin& tilelang_cubin(const std::string& entry_json) const;

  [[nodiscard]] at::Tensor inductor_operation(std::string_view operation,
                                              const std::vector<at::Tensor>& inputs) const;

  [[nodiscard]] TritonCubin& deep_gemm_cubin(const std::string& entry_json,
                                             std::uint32_t threads_per_block,
                                             std::uint32_t cluster_size) const;

  [[nodiscard]] const json::Value& humming_plan(const std::string& entry_json) const;

  [[nodiscard]] const CompileDevice& compile_device() const noexcept { return compile_device_; }

  void launch_triton(std::string_view kernel, TritonLaunchArgs& args,
                     std::string_view options_repr,
                     std::array<std::uint32_t, 3> grid,
                     CUstream stream) const;

  void prepare_triton(std::string_view kernel, const std::string& key) const;

  [[nodiscard]] bool runtime_compile_enabled() const noexcept { return false; }

  // Lazily initialized view of the linked DeepGEMM functions.
  [[nodiscard]] DeepGemmAot& deep_gemm() const;

  // Parsed JSON of the package data file registered under `name`.
  [[nodiscard]] const json::Value& data(std::string_view name) const;

  [[nodiscard]] int device_index() const noexcept { return device_index_; }
  [[nodiscard]] std::shared_ptr<const AotKernelPackage> package() const noexcept {
    return package_;
  }
  [[nodiscard]] const KernelManifest& manifest() const noexcept {
    return package_->manifest();
  }

 private:
  const KernelArtifactRecord& module_record(std::string_view operation) const;
  const TritonCubin& compiled_cubin(std::string_view kernel, const std::string& key,
                                    CUstream stream) const;
  // Throws unless `stream` is provably not capturing (a failed query counts
  // as capturing): compiles and module loads cannot run inside a capture.
  static void require_not_capturing(cudaStream_t stream, const std::string& what);
  // The stream this device's callers launch on (c10's current stream).
  [[nodiscard]] cudaStream_t current_stream() const;

  std::shared_ptr<const AotKernelPackage> package_;
  int device_index_;
  CompileDevice compile_device_;
  mutable std::mutex mutex_;
  mutable std::map<std::string, std::unique_ptr<AotLibrary>, std::less<>>
      libraries_;
  mutable std::map<std::string, json::Value, std::less<>> data_;
  mutable std::unique_ptr<DeepGemmAot> deep_gemm_;
  mutable std::mutex compile_mutex_;
  mutable std::map<std::string, std::unique_ptr<TritonCubin>, std::less<>> deep_gemm_cubins_;
  mutable std::map<std::string, json::Value, std::less<>> humming_plans_;

};

// Path-based consumers require an explicit native implementation.
[[nodiscard]] CompiledFlashinferModule compile_flashinfer_module(
    const AotKernelPackage& package, int device, std::string_view operation);

}  // namespace qvac_grid
