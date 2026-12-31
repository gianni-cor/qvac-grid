#include "qvac_grid/sampling/sampling_backend.h"

#include <stdexcept>
#include <string_view>

int main() {
  using qvac_grid::resolve_sampling_backend;
  using enum qvac_grid::SamplingBackend;
  if (resolve_sampling_backend("pytorch", false) != kPyTorch ||
      resolve_sampling_backend("flashinfer", true) != kPyTorch)
    return 1;
#ifdef QVAC_GRID_TEST_NATIVE_SAMPLER
  if (resolve_sampling_backend("", false) != kPyTorch) return 1;
  try {
    (void)resolve_sampling_backend("flashinfer", false);
    return 1;
  } catch (const std::invalid_argument& error) {
    if (std::string_view(error.what()).find("flashinfer") == std::string_view::npos) return 1;
  }
#else
  if (resolve_sampling_backend("", false) != kFlashInfer ||
      resolve_sampling_backend("flashinfer", false) != kFlashInfer)
    return 1;
#endif
}
