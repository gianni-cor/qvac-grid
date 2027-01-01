#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/model_registry.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    const auto registry = qvac_grid::ModelRegistry::from_file(argv[1]);
    const auto package = qvac_grid::KernelManifest::from_file(argv[2]);
    package.validate_production_abi();
    registry.require_startable(registry.resolve(package.architectures()), package);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
