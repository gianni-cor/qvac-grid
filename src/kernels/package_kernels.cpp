#include "qvac_grid/kernels/kernel_abi.h"
#include "qvac_grid/kernels/package_kernels.h"

#include "qvac_grid/kernels/deep_gemm_aot.h"
#ifdef QVAC_GRID_NATIVE_HUMMING
#include "qvac_grid/layers/moe/native_humming.h"
#endif

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <type_traits>
#include <iostream>
#include <stdexcept>

namespace qvac_grid {

namespace native_cuda {
const void* deep_gemm_symbol(std::string_view key);
}
extern "C" {
#define GRID_FLASHINFER_BINDING(operation, entry, symbol) \
  std::remove_pointer_t<grid_kernel::Entry> QVAC_GRID_ENTRY(symbol);
#include "flashinfer/native_entries.inc"
#undef GRID_FLASHINFER_BINDING
}

namespace {
grid_kernel::Entry linked_flashinfer(std::string_view operation, std::string_view entry) {
#define GRID_FLASHINFER_BINDING(op, name, symbol) \
  if (operation == #op && entry == #name) return &QVAC_GRID_ENTRY(symbol);
#include "flashinfer/native_entries.inc"
#undef GRID_FLASHINFER_BINDING
  return nullptr;
}
}  // namespace

PackageKernels::PackageKernels(std::shared_ptr<const AotKernelPackage> package,
                               int device_index)
    : package_(std::move(package)), device_index_(device_index) {
  if (!package_) throw std::invalid_argument("PackageKernels needs a package");
  if (!manifest().native_package())
    throw std::runtime_error("Grid native CUDA requires a native v5 package. Rebuild the kernel packages.");
  // Packaged modules hold SASS for exactly one architecture.
  cudaDeviceProp properties{};
  if (const cudaError_t status = cudaGetDeviceProperties(&properties, device_index_);
      status != cudaSuccess)
    throw std::runtime_error(std::string("cudaGetDeviceProperties: ") +
                             cudaGetErrorString(status));
  const std::string device_target =
      AotKernelPackage::compute_capability_target(properties.major, properties.minor);
#ifdef QVAC_GRID_NATIVE_TARGET
  if (device_target != QVAC_GRID_NATIVE_TARGET)
    throw std::runtime_error("Native CUDA kernels target " QVAC_GRID_NATIVE_TARGET
                             " but the device requires " + device_target);
#endif
  if (package_->manifest().target() != device_target)
    throw std::runtime_error("AOT package " + package_->manifest().manifest_id() +
                             " is built for " + package_->manifest().target() +
                             ", but device " + std::to_string(device_index_) + " (" +
                             properties.name + ") is " + device_target +
                             "; use the " + device_target + " package");
  compile_device_.index = device_index_;
  compile_device_.multiprocessors = properties.multiProcessorCount;
}

PackageKernels::~PackageKernels() = default;

CompiledFlashinferModule PackageKernels::flashinfer_module(std::string_view operation) const {
  if (operation == "trtllm_comm") {
    const auto& recipe = manifest().flashinfer_module(operation);
    const std::vector<std::string> symbols{QVAC_GRID_SYMBOL "trtllm_lamport_initialize",
                                           QVAC_GRID_SYMBOL "trtllm_allreduce_fusion"};
    for (const auto& symbol : symbols)
      if (recipe.abi_kind != QVAC_GRID_CALL_ABI ||
          std::find(recipe.entrypoints.begin(), recipe.entrypoints.end(), symbol) == recipe.entrypoints.end())
        throw std::runtime_error("FlashInfer communication recipe lacks native " + symbol);
    return {"builtin:trtllm_comm", {}, recipe.abi_kind, symbols};
  }
  throw std::runtime_error("Native CUDA implementation missing for FlashInfer " + std::string(operation));
}

CompiledFlashinferModule compile_flashinfer_module(const AotKernelPackage& package,
                                                   int device, std::string_view operation) {
  PackageKernels kernels(std::shared_ptr<const AotKernelPackage>(&package, [](const auto*) {}), device);
  return kernels.flashinfer_module(operation);
}

DeepGemmAot& PackageKernels::deep_gemm() const {
  std::lock_guard lock(mutex_);
  if (!deep_gemm_) deep_gemm_ = std::make_unique<DeepGemmAot>(*this);
  return *deep_gemm_;
}

void PackageKernels::require_not_capturing(cudaStream_t stream, const std::string& what) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  const cudaError_t status = cudaStreamIsCapturing(stream, &capture);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();  // the query's error is not sticky; do not leak it
    throw std::runtime_error(what + " is not built yet, and whether its stream is in a CUDA "
                             "graph capture cannot be determined (" +
                             cudaGetErrorString(status) + "); resolve it before capture");
  }
  if (capture != cudaStreamCaptureStatusNone)
    throw std::runtime_error(what + " is not built yet and cannot be compiled during CUDA "
                             "graph capture; resolve it before capture");
}

cudaStream_t PackageKernels::current_stream() const {
  return c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index_)).stream();
}

const KernelArtifactRecord& PackageKernels::module_record(
    std::string_view operation) const {
  constexpr std::string_view prefix = "sgl_kernel_jit_";
  if (manifest().native_package() && operation.starts_with(prefix))
    operation.remove_prefix(prefix.size());
  for (const auto& artifact : package_->manifest().artifacts()) {
    if (artifact.abi_kind == QVAC_GRID_CALL_ABI && artifact.operation == operation)
      return artifact;
  }
  throw std::runtime_error("AOT package " + package_->manifest().manifest_id() +
                           " has no kernel module " + std::string(operation));
}

std::string PackageKernels::find_jit_module(const std::string& id) const {
  const auto prefixed = "sgl_kernel_jit_" + id;
  const bool bare = has_module(id), recorded = has_module(prefixed);
  if (bare && recorded)
    throw std::runtime_error("kernel package " + manifest().manifest_id() +
                             " has both " + id + " and " + prefixed);
  return bare ? id : recorded ? prefixed : std::string();
}
bool PackageKernels::has_module(std::string_view operation) const {
  if (const auto* module = manifest().find_flashinfer_module(operation))
    return module->abi_kind == QVAC_GRID_CALL_ABI;
  for (const auto& artifact : package_->manifest().artifacts()) {
    if (artifact.abi_kind == QVAC_GRID_CALL_ABI && artifact.operation == operation)
      return true;
  }
  return false;
}

void PackageKernels::require_c10_operator(std::string_view entrypoint) const {
  const KernelArtifactRecord* record = nullptr;
  for (const auto& artifact : manifest().artifacts()) {
    if (artifact.abi_kind == "c10_dispatcher" &&
        std::find(artifact.entrypoints.begin(), artifact.entrypoints.end(), entrypoint) !=
            artifact.entrypoints.end()) {
      if (record) throw std::invalid_argument("Ambiguous C10 package operator: " + std::string(entrypoint));
      record = &artifact;
    }
  }
  if (!record) throw std::invalid_argument("AOT package " + manifest().manifest_id() +
      " has no C10 operator " + std::string(entrypoint));
  std::lock_guard lock(mutex_);
  auto& library = libraries_[record->operation];
  if (!library) {
    const c10::cuda::CUDAGuard guard(device_index_);
    require_not_capturing(current_stream(), "C10 " + std::string(entrypoint));
    library = package_->load_c10_dispatcher(*record);
  }
}

grid_kernel::Entry PackageKernels::kernel_function(std::string_view operation,
                                                std::string_view entrypoint) const {
  if (const auto* recipe = manifest().find_flashinfer_module(operation)) {
    const std::string symbol = QVAC_GRID_SYMBOL + std::string(entrypoint);
    if (recipe->abi_kind != QVAC_GRID_CALL_ABI ||
        std::find(recipe->entrypoints.begin(), recipe->entrypoints.end(), symbol) == recipe->entrypoints.end())
      throw std::runtime_error("FlashInfer recipe does not export " + symbol);
    if (auto function = linked_flashinfer(operation, entrypoint)) return function;
    throw std::runtime_error("Native CUDA implementation missing for FlashInfer " + std::string(operation));
  }
  const KernelArtifactRecord& record = module_record(operation);
  const std::string symbol = QVAC_GRID_SYMBOL + std::string(entrypoint);
  bool listed = false;
  for (const auto& name : record.entrypoints) listed |= name == symbol;
  if (!listed)
    throw std::runtime_error("kernel module " + std::string(operation) +
                             " does not export " + symbol);
  std::lock_guard lock(mutex_);
  auto found = libraries_.find(operation);
  if (found == libraries_.end())
    found = libraries_
                .emplace(std::string(operation), package_->load_kernel_module(record))
                .first;
  return reinterpret_cast<grid_kernel::Entry>(found->second->symbol(symbol));
}

grid_kernel::Entry PackageKernels::cute_dsl_function(std::string_view operation,
                                                    const std::string& entry_json,
                                                    std::string_view entrypoint,
                                                    json::Value* metadata) const {
  throw std::runtime_error("Native CUDA implementation missing for operation " + std::string(operation));
}

void PackageKernels::prepare_cute_dsl(std::string_view operation,
                                      const std::vector<std::string>& entries_json) const {
  throw std::runtime_error("Native CUDA implementation missing for operation " + std::string(operation));
}

at::Tensor PackageKernels::inductor_operation(std::string_view operation,
                                            const std::vector<at::Tensor>& inputs) const {
  throw std::runtime_error("Native CUDA implementation missing for operation " + std::string(operation));
}

const TritonCubin& PackageKernels::tilelang_cubin(const std::string& entry_json) const {
  throw std::runtime_error("Native CUDA implementation missing for TileLang " + entry_json);
}

TritonCubin& PackageKernels::deep_gemm_cubin(const std::string& entry_json,
                                             std::uint32_t threads_per_block,
                                             std::uint32_t cluster_size) const {
  if (const auto* symbol = native_cuda::deep_gemm_symbol(entry_json)) {
    std::lock_guard lock(compile_mutex_);
    auto& linked = deep_gemm_cubins_[entry_json];
    if (!linked) {
      require_not_capturing(current_stream(), "DeepGEMM CUDA C++ " + entry_json);
      linked = std::make_unique<TritonCubin>(symbol, threads_per_block, device_index_,
                                             /*launch_pdl=*/true, cluster_size);
    }
    return *linked;
  }
  throw std::runtime_error("Native CUDA implementation missing for DeepGEMM " + entry_json);
}

const json::Value& PackageKernels::humming_plan(const std::string& entry_json) const {
  const std::string what = "humming MoE GEMM " + entry_json;
#ifdef QVAC_GRID_NATIVE_HUMMING
  std::lock_guard lock(compile_mutex_);
  if (const auto found = humming_plans_.find(entry_json); found != humming_plans_.end())
    return found->second;
  require_not_capturing(current_stream(), what);
  json::Value plan = humming::native_plan(entry_json, compile_device_.multiprocessors);
  std::cerr << "humming native: " << entry_json << " -> "
            << plan.at("intervals").array().size() << " linked intervals\n";
  return humming_plans_.emplace(entry_json, std::move(plan)).first->second;
#else
  throw std::runtime_error("Native CUDA implementation missing for " + what);
#endif
}

void PackageKernels::prepare_triton(std::string_view kernel, const std::string& key) const {
  (void)compiled_cubin(kernel, key, reinterpret_cast<CUstream>(current_stream()));
}

void PackageKernels::launch_triton(std::string_view kernel, TritonLaunchArgs& args,
                                   std::string_view options_repr,
                                   std::array<std::uint32_t, 3> grid,
                                   CUstream stream) const {
  const std::string key = args.key(options_repr);
  compiled_cubin(kernel, key, stream)
      .launch(grid[0], grid[1], grid[2], args.launch_arguments(), stream);
}

const TritonCubin& PackageKernels::compiled_cubin(std::string_view kernel,
                                                  const std::string& key,
                                                  CUstream stream) const {
  throw std::runtime_error("Native CUDA implementation missing for Triton " + std::string(kernel) + " " + key);
}

const json::Value& PackageKernels::data(std::string_view name) const {
  std::lock_guard lock(mutex_);
  if (const auto found = data_.find(name); found != data_.end())
    return found->second;
  const PackageDataFile& file = package_->manifest().data_file(name);
  std::ifstream input(package_->artifact_path_for_data(file), std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read AOT package data file " + file.file);
  std::ostringstream contents;
  contents << input.rdbuf();
  return data_.emplace(std::string(name), json::parse(contents.str()))
      .first->second;
}

}  // namespace qvac_grid
