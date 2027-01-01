#pragma once

// Use a borrowed descriptor for the duration of a launch. Retained tensors
// are explicitly marked OwnedTensor and share their LibTorch storage.
#include "qvac_grid/kernels/tensor_bridge.h"
#include "qvac_grid/kernels/aot_library.h"

#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace qvac_grid {

// Argument passed as an owning grid_kernel::Tensor (DLPack shares the LibTorch
// storage), for entrypoints typed Tensor instead of TensorView.
struct OwnedTensor {
  at::Tensor tensor;
};

namespace kernel_call_detail {

template <typename T>
auto hold(const T& value) {
  if constexpr (std::is_same_v<std::decay_t<T>, at::Tensor>) {
    return tensor_bridge::DlView(value);
  } else if constexpr (std::is_same_v<std::decay_t<T>, OwnedTensor>) {
    return tensor_bridge::owning_tensor(value.tensor);
  } else {
    return value;
  }
}

template <typename T>
decltype(auto) pass(T& held) {
  if constexpr (std::is_same_v<std::decay_t<T>, tensor_bridge::DlView>) {
    return held.view();
  } else {
    return held;
  }
}

}  // namespace kernel_call_detail

template <typename... Args>
grid_kernel::Value kernel_call(grid_kernel::Entry function, const at::Device& device,
                           const Args&... args) {
  tensor_bridge::StreamScope stream(device);
  AotCallScope call(reinterpret_cast<void*>(function));
  auto held = std::make_tuple(kernel_call_detail::hold(args)...);
  return std::apply(
      [&](auto&... values) {
        return grid_kernel::invoke(function, kernel_call_detail::pass(values)...);
      },
      held);
}

}  // namespace qvac_grid
