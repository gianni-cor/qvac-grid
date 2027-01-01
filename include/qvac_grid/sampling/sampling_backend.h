#pragma once

#include <string_view>

namespace qvac_grid {

// --sampling-backend.
enum class SamplingBackend { kFlashInfer, kPyTorch };

// FlashInfer is opt-in. An unset backend or deterministic inference selects PyTorch.
[[nodiscard]] SamplingBackend resolve_sampling_backend(std::string_view flag,
                                                       bool enable_deterministic_inference);

}  // namespace qvac_grid
