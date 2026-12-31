#pragma once

#include <string_view>

namespace qvac_grid {

// --sampling-backend.
enum class SamplingBackend { kFlashInfer, kPyTorch };

// An unset backend uses PyTorch on native CUDA and FlashInfer on builds
// with the sampling module. Deterministic inference always uses PyTorch.
[[nodiscard]] SamplingBackend resolve_sampling_backend(std::string_view flag,
                                                       bool enable_deterministic_inference);

}  // namespace qvac_grid
