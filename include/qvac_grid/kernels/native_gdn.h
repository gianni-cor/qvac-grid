#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace qvac_grid::native_cuda {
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
