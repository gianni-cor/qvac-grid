#pragma once

// Shared storage, dtype and CUDA stream handling for packaged operators.
#include "qvac_grid/kernels/kernel_entry.h"
#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid::tensor_bridge {

inline DLDataType dl_dtype(at::ScalarType type) {
  switch (type) {
    case at::kBFloat16:
      return {kDLBfloat, 16, 1};
    case at::kHalf:
      return {kDLFloat, 16, 1};
    case at::kFloat:
      return {kDLFloat, 32, 1};
    case at::kShort:
      return {kDLInt, 16, 1};
    case at::kInt:
      return {kDLInt, 32, 1};
    case at::kLong:
      return {kDLInt, 64, 1};
    case at::kByte:
      return {kDLUInt, 8, 1};
    case at::kUInt64:
      return {kDLUInt, 64, 1};
    case at::kChar:
      return {kDLInt, 8, 1};
    case at::kBool:
      return {kDLBool, 8, 1};
    case at::kFloat8_e8m0fnu:
      return {kDLFloat8_e8m0fnu, 8, 1};
    case at::kFloat8_e4m3fn:
      return {kDLFloat8_e4m3fn, 8, 1};
    default:
      throw std::invalid_argument("unsupported kernel dtype for LibTorch tensor");
  }
}

inline at::ScalarType torch_dtype(DLDataType type) {
  if (type.lanes != 1)
    throw std::invalid_argument("vector DLPack dtypes are unsupported");
  if (type.code == kDLUInt && type.bits == 8) return at::kByte;
  if (type.code == kDLUInt && type.bits == 64) return at::kUInt64;
  if (type.code == kDLInt && type.bits == 8) return at::kChar;
  if (type.code == kDLBool && type.bits == 8) return at::kBool;
  if (type.code == kDLInt && type.bits == 32) return at::kInt;
  if (type.code == kDLInt && type.bits == 64) return at::kLong;
  if (type.code == kDLFloat && type.bits == 16) return at::kHalf;
  if (type.code == kDLFloat && type.bits == 32) return at::kFloat;
  if (type.code == kDLBfloat && type.bits == 16) return at::kBFloat16;
  if (type.code == kDLFloat8_e4m3fn && type.bits == 8)
    return at::kFloat8_e4m3fn;
  if (type.code == kDLFloat8_e8m0fnu && type.bits == 8)
    return at::kFloat8_e8m0fnu;
  throw std::invalid_argument("unsupported DLPack dtype for LibTorch allocation");
}

#ifndef QVAC_GRID_NATIVE_PACKAGES
struct TorchManagedTensor {
  DLManagedTensorVersioned managed{};
  at::Tensor tensor;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
};

inline void delete_torch_managed_tensor(DLManagedTensorVersioned* self) {
  delete static_cast<TorchManagedTensor*>(self->manager_ctx);
}

inline int allocate_torch_managed_tensor(
    DLTensor* prototype, DLManagedTensorVersioned** out, void* error_context,
    void (*set_error)(void*, const char*, const char*)) noexcept {
  try {
    if (prototype == nullptr || out == nullptr || prototype->ndim < 0)
      throw std::invalid_argument("invalid DLPack allocation prototype");
    std::vector<std::int64_t> shape;
    shape.assign(prototype->shape, prototype->shape + prototype->ndim);
    at::Device device = prototype->device.device_type == kDLCUDA
        ? at::Device(at::kCUDA, prototype->device.device_id)
        : at::Device(at::kCPU);
    auto* holder = new TorchManagedTensor;
    try {
      holder->tensor = at::empty(
          shape, at::TensorOptions().device(device).dtype(
                     torch_dtype(prototype->dtype)));
      holder->shape.assign(
          holder->tensor.sizes().begin(), holder->tensor.sizes().end());
      holder->strides.assign(
          holder->tensor.strides().begin(), holder->tensor.strides().end());
      holder->managed.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
      holder->managed.manager_ctx = holder;
      holder->managed.deleter = &delete_torch_managed_tensor;
      holder->managed.flags = 0;
      holder->managed.dl_tensor = {
          .data = holder->tensor.data_ptr(),
          .device = prototype->device,
          .ndim = static_cast<std::int32_t>(holder->shape.size()),
          .dtype = prototype->dtype,
          .shape = holder->shape.data(),
          .strides = holder->strides.data(),
          .byte_offset = 0,
      };
      *out = &holder->managed;
      return 0;
    } catch (...) {
      delete holder;
      throw;
    }
  } catch (const std::exception& error) {
    if (set_error) set_error(error_context, "RuntimeError", error.what());
    return -1;
  } catch (...) {
    if (set_error)
      set_error(error_context, "RuntimeError",
                "unknown LibTorch DLPack allocation failure");
    return -1;
  }
}

#endif
// Non-owning DLTensor view over a LibTorch tensor that stays alive for the
// duration of one call.
struct DlView {
  DLTensor tensor{};

  explicit DlView(const at::Tensor& value) {
    tensor.data = value.data_ptr();
    tensor.device = {
        value.is_cuda() ? kDLCUDA : kDLCPU,
        static_cast<std::int32_t>(value.is_cuda() ? value.get_device() : 0)};
    tensor.ndim = static_cast<std::int32_t>(value.dim());
    tensor.dtype = dl_dtype(value.scalar_type());
    tensor.shape = const_cast<int64_t*>(value.sizes().data());
    tensor.strides = const_cast<int64_t*>(value.strides().data());
    tensor.byte_offset = 0;
  }

  [[nodiscard]] grid_kernel::TensorView view() const {
    return grid_kernel::TensorView(&tensor);
  }
};

// Owning kernel tensor that keeps the LibTorch storage alive through DLPack.
inline grid_kernel::Tensor owning_tensor(const at::Tensor& value) {
  return grid_kernel::Tensor::FromDLPack(at::toDLPack(value));
}

// Bind the caller's CUDA stream and allocator for the duration of one launch.
class StreamScope final {
 public:
  explicit StreamScope(const at::Device& device) : device_(device.index()) {
    if (cudaGetDevice(&previous_device_) != cudaSuccess ||
        cudaSetDevice(device_) != cudaSuccess) {
      throw std::runtime_error("CUDA device selection failed for kernel call");
    }
    current_ = c10::cuda::getCurrentCUDAStream(device_).stream();
    if (grid_kernel::set_stream(kDLCUDA, device_, current_, &previous_) != 0) {
      cudaSetDevice(previous_device_);
      throw std::runtime_error("grid_kernel::set_stream failed for kernel call");
    }
#ifdef QVAC_GRID_NATIVE_PACKAGES
    previous_allocator_ = grid_kernel::current.allocate;
    grid_kernel::current.allocate = [](grid_kernel::ShapeView shape, DLDataType dtype, DLDevice device) {
      auto target = device.device_type == kDLCUDA ? at::Device(at::kCUDA, device.device_id)
                                                  : at::Device(at::kCPU);
      return owning_tensor(at::empty(at::IntArrayRef(shape.data(), shape.size()),
                           at::TensorOptions().device(target).dtype(torch_dtype(dtype))));
    };
#else
    if (TVMFFIEnvSetDLPackManagedTensorAllocator(
            &allocate_torch_managed_tensor, 0, &previous_allocator_) != 0) {
      grid_kernel::set_stream(kDLCUDA, device_, previous_, nullptr);
      cudaSetDevice(previous_device_);
      throw std::runtime_error(
          "TVMFFIEnvSetDLPackManagedTensorAllocator failed");
    }
#endif
  }
  ~StreamScope() {
#ifdef QVAC_GRID_NATIVE_PACKAGES
    grid_kernel::current.allocate = previous_allocator_;
#else
    TVMFFIEnvSetDLPackManagedTensorAllocator(previous_allocator_, 0, nullptr);
#endif
    grid_kernel::set_stream(kDLCUDA, device_, previous_, nullptr);
    cudaSetDevice(previous_device_);
  }
  StreamScope(const StreamScope&) = delete;
  StreamScope& operator=(const StreamScope&) = delete;

 private:
  std::int32_t device_;
  int previous_device_{};
  grid_kernel::Stream current_{nullptr};
  grid_kernel::Stream previous_{nullptr};
#ifdef QVAC_GRID_NATIVE_PACKAGES
  decltype(grid_kernel::Context::allocate) previous_allocator_{};
#else
  DLPackManagedTensorAllocator previous_allocator_{nullptr};
#endif
};

}  // namespace qvac_grid::tensor_bridge
