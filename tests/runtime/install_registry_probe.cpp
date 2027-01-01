#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_loader/model_registry.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--registry-contract") {
      auto fixture = [](std::string_view revision) {
        return std::string("{\"format_version\":2,\"kernel_abi\":\"") + std::string(revision) +
            "\",\"entries\":[{\"architecture\":\"Test\",\"upstream_module\":\"test\","
            "\"capability\":\"excluded\",\"native_status\":\"excluded\",\"aot_manifest_id\":\"\","
            "\"source_sha256\":\"" + std::string(64, '0') + "\"}]}";
      };
      const auto revision = qvac_grid::KernelManifest::native_abi;
      (void)qvac_grid::ModelRegistry::from_json(fixture(revision));
      bool rejected = false;
      try { (void)qvac_grid::ModelRegistry::from_json(fixture(std::string(40, 'f'))); }
      catch (const std::runtime_error&) { rejected = true; }
      if (!rejected) throw std::runtime_error("registry from another kernel ABI accepted");
      std::cout << "registry accepts exactly the build kernel ABI\n";
      return 0;
    }
    if (argc != 3) throw std::invalid_argument("usage: ARTIFACT_ROOT EXPECTED_REGISTRY");
    const auto path = qvac_grid::find_model_registry(argv[1]);
    if (path != std::filesystem::canonical(argv[2]))
      throw std::runtime_error("registry resolved outside the installed layout");
    const auto registry = qvac_grid::ModelRegistry::from_file(path);
    if (registry.entries().empty()) throw std::runtime_error("empty installed registry");
    const auto manifest = std::filesystem::path(argv[1]) / "manifest.json";
    if (std::filesystem::is_regular_file(manifest))
      qvac_grid::KernelManifest::from_file(manifest).verify_all(manifest.parent_path());
    std::cout << "installed_registry=" << path << " entries=" << registry.entries().size() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
