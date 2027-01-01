// Every package of one artifact target (<artifacts>/<target>/<package>/):
// the device's kernel target selects it, preflight (which rejects another
// target), kernel records equal to the module spec's entries for the package
// and target, every kernel library loads, and the loader rejects a missing
// entrypoint and a cross-ABI substitution.
#include "qvac_grid/kernels/kernel_abi.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

// Library files of the kernel module spec entries that name this package
// and target: <output>_<target>a.so.
std::set<std::string> spec_module_files(const qvac_grid::json::Value& document,
                                        const std::string& package,
                                        const std::string& target) {
  const auto contains = [](const qvac_grid::json::Value& list, const std::string& value) {
    return std::any_of(list.array().begin(), list.array().end(),
                       [&](const auto& item) { return item.string() == value; });
  };
  std::set<std::string> files;
  for (const auto& module : document.at("modules").array()) {
    if (!contains(module.at("packages"), package) || !contains(module.at("targets"), target))
      continue;
    // Match the package-specific target restrictions in tools/aot/kernel_specs.py.
    const auto& fields = module.object();
    if (auto it = fields.find("package_targets"); it != fields.end()) {
      const auto& restrictions = it->second.object();
      auto allowed = restrictions.find(package);
      if (allowed != restrictions.end() && !contains(allowed->second, target)) continue;
    }
    files.insert(module.at("output").string() + "_" + target + "a.so");
  }
  return files;
}

void check_package(const std::filesystem::path& directory, const std::string& target,
                   const qvac_grid::json::Value& spec) {
  const std::string name = target + "/" + directory.filename().string();
  const auto fail = [&](const std::string& message) { return name + ": " + message; };
  auto manifest = qvac_grid::KernelManifest::from_file((directory / "manifest.json").string());
  require(manifest.target() == target, fail("manifest target " + manifest.target()));
  require(!manifest.architectures().empty() && !manifest.artifacts().empty(),
          fail("manifest lists no architecture or artifact"));
  // Every record serves this rank count: its own, or any when TP-independent.
  const auto tensor_parallel_size = manifest.artifacts().front().tensor_parallel_size;
  const auto architecture = manifest.architectures().front();
  qvac_grid::AotKernelPackage package(std::move(manifest), directory);
  package.preflight(architecture, target, tensor_parallel_size);
  // A package of another GPU target is rejected naming both targets.
  std::string mismatch;
  try {
    package.preflight(architecture, "sm1", tensor_parallel_size);
  } catch (const std::runtime_error& error) {
    mismatch = error.what();
  }
  require(mismatch.find("is built for " + target + ", but the GPU is sm1") !=
              std::string::npos,
          fail("preflight did not reject the sm1 target by name: " + mismatch));

  // Runtime compiler recipes never contribute binaries to the package.
  std::size_t module_records = 0;
  std::set<std::string> module_files;
  std::size_t triton_records = 0;
  std::size_t deep_gemm_records = 0;
  std::size_t runtime_records = 0;
  for (const auto& artifact : package.manifest().artifacts()) {
    if (artifact.abi_kind == QVAC_GRID_CALL_ABI) {
      ++module_records;
      module_files.insert(artifact.file);
      auto library = package.load_kernel_module(artifact);
      require(library != nullptr, fail("kernel library did not load: " + artifact.file));
    } else if (artifact.abi_kind == "triton_cuda_driver") {
      ++triton_records;
    } else if (artifact.abi_kind == "deep_gemm_cuda_driver") {
      ++deep_gemm_records;
    } else if (artifact.abi_kind == "native_runtime_dependency") {
      ++runtime_records;
    }
  }
  // The package lists exactly the kernel modules the spec builds for this
  // package and target.
  const auto expected = spec_module_files(spec, directory.filename().string(), target);
  require(!expected.empty(), fail("the spec lists no kernel modules for the package"));
  require(module_files.size() == module_records, fail("duplicate kernel record file"));
  for (const auto& file : expected)
    require(module_files.contains(file), fail("package lacks spec kernel module " + file));
  for (const auto& file : module_files)
    require(expected.contains(file), fail("package carries kernel module outside the spec: " + file));
  require(triton_records == 0, fail("the package ships Triton cubins"));
  require(package.manifest().triton_runtime_compile(),
          fail("package does not compile Triton at run time"));
  require(deep_gemm_records == 0, fail("the package ships DeepGEMM cubins"));
  require(runtime_records == 0, fail("the package ships runtime dependencies"));
  const auto loaded_ids = package.loaded_artifact_ids();
  require(loaded_ids.size() == module_records,
          fail("runtime artifact telemetry missed or duplicated a loaded record"));
  require(std::is_sorted(loaded_ids.begin(), loaded_ids.end()),
          fail("runtime artifact telemetry is not deterministic"));
  require(std::all_of(
              loaded_ids.begin(), loaded_ids.end(),
              [&](const std::string& id) {
                return id.starts_with(package.manifest().manifest_id() + "/");
              }),
          fail("runtime artifact telemetry did not use stable manifest IDs"));

  const auto& module_artifact = *std::find_if(
      package.manifest().artifacts().begin(),
      package.manifest().artifacts().end(), [](const auto& artifact) {
        return artifact.abi_kind == QVAC_GRID_CALL_ABI;
      });
  auto missing_symbol = module_artifact;
  missing_symbol.entrypoints = {QVAC_GRID_SYMBOL "intentionally_absent"};
  bool missing_symbol_rejected = false;
  try {
    (void)package.load_kernel_module(missing_symbol);
  } catch (const std::runtime_error& error) {
    missing_symbol_rejected =
        std::string(error.what()).find("missing symbol") != std::string::npos;
  }
  require(missing_symbol_rejected, fail("missing kernel entrypoint was not rejected"));

  auto wrong_abi = module_artifact;
  wrong_abi.abi_kind = "triton_cuda_driver";
  bool wrong_abi_rejected = false;
  try {
    (void)package.load_kernel_module(wrong_abi);
  } catch (const std::runtime_error&) {
    wrong_abi_rejected = true;
  }
  require(wrong_abi_rejected, fail("cross-ABI substitution was not rejected"));

  std::cout << "aot_kernel_package_smoke: " << name
            << " records=" << package.manifest().artifacts().size()
            << " modules=" << module_records << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error(
          "usage: aot_kernel_package_smoke TARGET_ARTIFACT_DIR MODULE_SPEC DEVICE");
    }
    auto root = std::filesystem::path(argv[1]).lexically_normal();
    if (root.filename().empty()) root = root.parent_path();
    const std::string target = root.filename().string();
    // The device, not the configured build, names the packages that apply.
    const int device = std::stoi(argv[3]);
    const auto device_target = qvac_grid::AotKernelPackage::device_target(device);
    require(device_target == target,
            "device " + std::to_string(device) + " is " + device_target +
                ", but the packages under test are " + target);
    bool missing_device_rejected = false;
    try {
      (void)qvac_grid::AotKernelPackage::device_target(-1);
    } catch (const std::runtime_error& error) {
      missing_device_rejected =
          std::string(error.what()).find("CUDA device -1") != std::string::npos;
    }
    require(missing_device_rejected, "a nonexistent device was given a kernel target");
    std::ifstream stream(argv[2]);
    if (!stream) throw std::runtime_error(std::string("cannot read ") + argv[2]);
    std::ostringstream text;
    text << stream.rdbuf();
    const auto spec = qvac_grid::json::parse(text.str());

    std::vector<std::filesystem::path> packages;
    for (const auto& entry : std::filesystem::directory_iterator(root))
      if (entry.is_directory() && std::filesystem::is_regular_file(entry.path() / "manifest.json"))
        packages.push_back(entry.path());
    std::sort(packages.begin(), packages.end());
    require(!packages.empty(), "no packages in " + root.string());
    for (const auto& directory : packages) check_package(directory, target, spec);
    std::cout << "aot_kernel_package_smoke: PASS target=" << target
              << " packages=" << packages.size() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "aot_kernel_package_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
