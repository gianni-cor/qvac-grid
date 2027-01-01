#pragma once
#include "qvac_grid/kernels/kernel_abi.h"

#ifdef QVAC_GRID_NATIVE_PACKAGES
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
#else
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/container/tuple.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>
namespace grid_kernel {
using Entry = TVMFFISafeCallType;
using Stream = TVMFFIStreamHandle;
using Value = tvm::ffi::Any;
using View = tvm::ffi::AnyView;
using tvm::ffi::ObjectRef;
using tvm::ffi::Optional;
using tvm::ffi::Array;
using tvm::ffi::Tuple;
using tvm::ffi::Tensor;
using tvm::ffi::TensorView;
using tvm::ffi::ShapeView;
inline auto set_stream = TVMFFIEnvSetStream;
template<class... A> Value invoke(Entry fn, const A&... args) {
  return tvm::ffi::Function::InvokeExternC(nullptr,fn,args...);
}
}  // namespace grid_kernel
#endif
