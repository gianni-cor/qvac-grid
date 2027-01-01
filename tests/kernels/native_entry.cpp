#include "qvac_grid/kernels/native/entry.h"

namespace {
using namespace grid_kernel;

void require(bool ok) {
  if (!ok) throw std::runtime_error("native kernel entry test failed");
}

int read_size(TensorView tensor, Optional<int> add) {
  require(current.stream != nullptr);
  return tensor.size(-1) + add.value_or(0);
}

QVAC_GRID_EXPORT(read_size, read_size)

template <class... Args>
void reject(Args... args) {
  try {
    invoke(qvac_grid_call_read_size, args...);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("accepted invalid kernel arguments");
}
}  // namespace

int main() {
  using namespace grid_kernel;
  int released = 0;
  int64_t size = 8, stride = 1;
  DLManagedTensor managed{};
  managed.manager_ctx = &released;
  managed.deleter = [](DLManagedTensor* t) { ++*static_cast<int*>(t->manager_ctx); };
  managed.dl_tensor.shape = &size;
  managed.dl_tensor.strides = &stride;
  managed.dl_tensor.ndim = 1;
  DLManagedTensor* retained;
  {
    auto t = Tensor::FromDLPack(&managed);
    Scope guard({reinterpret_cast<cudaStream_t>(&managed), nullptr});
    require(invoke(qvac_grid_call_read_size, t, std::nullopt).cast<int>() == 8);
    require(invoke(qvac_grid_call_read_size, TensorView(t), Optional<int>(3)).cast<int>() == 11);
    reject(t);
    reject(t, 3, 4);
    reject(7, 3);
    reject(t, 1.5);
    retained = t.ToDLPack();
  }
  require(!current.stream && !released && retained->dl_tensor.shape[0] == 8);
  retained->deleter(retained);
  require(released == 1);
}
