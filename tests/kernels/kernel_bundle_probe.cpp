#include "qvac_grid/kernels/kernel_bundle.h"
#include "qvac_grid/models/qwen4_exp/qwen_artifact_package.h"
#include <iostream>
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--revision") {
      std::cout << qvac_grid::KernelManifest::runtime_sglang_commit() << '\n';
      return 0;
    }
    if (argc != 4 && argc != 5) return 2;
    if (std::string(argv[3]) == "package-alias") {
      const auto manifest = qvac_grid::KernelManifest::from_file(argv[1]);
      const auto directory = std::filesystem::path(argv[1]).parent_path();
      manifest.verify_all(directory);
      const auto path = qvac_grid::artifact_package_detail::required_artifact(manifest, directory, argv[2]);
      if (std::filesystem::path(path).filename() != argv[2] ||
          qvac_grid::artifact_package_detail::optional_artifact(manifest, directory, argv[2]) != path)
        throw std::runtime_error("installed alias lost its manifest name");
      return 0;
    }
    qvac_grid::KernelBundle bundle(argv[1], argv[2], 90, argc == 5 ? argv[4] : "");
    const auto a = qvac_grid::json::parse("{\"arch\":90,\"device\":7,\"multiprocessors\":132}");
    const auto b = qvac_grid::json::parse("{\"multiprocessors\":132,\"device\":0,\"arch\":90}");
    if (qvac_grid::kernel_bundle_identity(a) != qvac_grid::kernel_bundle_identity(b)) return 4;
    const auto request = qvac_grid::json::parse(argv[3]);
    const auto result = bundle.lookup(qvac_grid::kernel_bundle_identity(request));
    if (!result.at("cached").boolean() || result.at("seconds").number() != 0.0) return 3;
    if (request.object().contains("kernel")) {
      if (result.at("symbol").string() != "test_symbol" || result.at("num_warps").integer() != 4 ||
          result.at("shared").integer() != 64 || result.at("cluster_size").integer() != 1) return 3;
      std::cout << result.at("cubin").string() << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
