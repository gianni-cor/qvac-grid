#pragma once
#include "qvac_grid/kernels/kernel_abi.h"

#include "qvac_grid/kernels/native/entry.h"
namespace grid_kernel {
using View = Value;
using Stream = cudaStream_t;
inline int set_stream(DLDeviceType, int, Stream stream, Stream* previous) {
  if (previous) *previous = current.stream;
  current.stream = stream;
  return 0;
}
}  // namespace grid_kernel
