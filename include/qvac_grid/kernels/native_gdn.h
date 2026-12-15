#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace qvac_grid::native_cuda {
// The linked SM90 kernel uses grouped value heads and the HMMA fixup.
constexpr bool supports_gdn_prefill(std::int64_t key_heads, std::int64_t value_heads) {
  return key_heads > 0 && value_heads > 16 && value_heads > key_heads &&
         value_heads % key_heads == 0;
}

// Packed [token, head, 128] BF16 inputs and output, FP32 [batch, head, V, K] states.
struct GdnPrefill {
  void* output;
  float* state;
  const void* q;
  const void* k;
  const void* v;
  const float* initial;
  const float* alpha;
  const float* beta;
  const std::int64_t* offsets;
  std::uint8_t* workspace;
  int batch;
  int heads;
  int values;
  std::int64_t tokens;
  int sms;
  float* checkpoints;
  const std::int64_t* checkpoint_starts;
  int checkpoint_period;
  bool context_parallel;
  const std::int64_t* checkpoint_blocks = nullptr;
};
void gdn_prefill(cudaStream_t stream, const GdnPrefill& args);
}  // namespace qvac_grid::native_cuda
