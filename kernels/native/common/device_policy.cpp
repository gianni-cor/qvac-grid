#include "native_shapes.h"

#ifdef QVAC_GRID_NATIVE_DEVICE_TUNING
#include <ATen/cuda/CUDAContext.h>

namespace qvac_grid::native_shapes {
int current_device_policy() {
  // ATen caches properties by CUDA ordinal. Recheck the pointer across
  // device guards and rematch the name only when the device changes.
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  thread_local const cudaDeviceProp* previous = nullptr;
  thread_local int policy = 0;
  if (previous != properties) {
    policy = device_policy(properties->name, properties->multiProcessorCount);
    previous = properties;
  }
  return policy;
}
}  // namespace qvac_grid::native_shapes
#endif
