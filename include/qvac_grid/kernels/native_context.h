#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace qvac_grid::native_cuda {
// Each non-final context chunk supplies the initial state for its successor.
// Chunk offsets and sequence-to-chunk offsets are device tensors.
struct ContextChunks {
  const void* key;
  const void* value;
  const float* alpha;
  const float* beta;
  const float* initial;
  const std::int64_t* offsets;
  const std::int64_t* sequences;
  void* transformed;
  float* transfer;
  float* local;
  float* fixed;
  int batch;
  int heads;
  int values;
  int chunks;
  int length;
};
void prepare_context(cudaStream_t stream, const ContextChunks& chunks);
}  // namespace qvac_grid::native_cuda
