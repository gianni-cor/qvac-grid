#pragma once

// C++17 module boundary. Host and device modules use the same C++ standard
// library ABI. Tensor arguments borrow shape, strides and storage for a call.
// Only explicitly retained tensors cross a call boundary with shared ownership.
#include <ATen/dlpack.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace grid_kernel {
template<class T> using Optional = std::optional<T>;
template<class T> using Array = std::vector<T>;
template<class... Ts> struct Tuple : std::tuple<Ts...> {
  using std::tuple<Ts...>::tuple;
  template<size_t I> decltype(auto) get() const { return std::get<I>(*this); }
};

class ShapeView {
  const int64_t* values_;
  size_t count_;
 public:
  ShapeView(const int64_t* v, size_t n) : values_(v), count_(n) {}
  ShapeView(const std::vector<int64_t>& v) : ShapeView(v.data(),v.size()) {}
  ShapeView(std::initializer_list<int64_t> list) : ShapeView(list.begin(),list.size()) {}
  const int64_t* data() const { return values_; }
  size_t size() const { return count_; }
  auto begin() const { return data(); }
  auto end() const { return data()+size(); }
  int64_t operator[](size_t i) const { return values_[i]; }
};
using Shape = std::vector<int64_t>;

struct TensorView {
  const DLTensor* ptr = nullptr;
  TensorView() = default;
  explicit TensorView(const DLTensor* t) : ptr(t) {}
  void* data_ptr() const { return ptr->data; }
  int ndim() const { return ptr->ndim; }
  int dim() const { return ndim(); }
  int axis(int i) const {
    if (i < 0) i += ndim();
    if (i < 0 || i >= ndim()) throw std::out_of_range("kernel tensor dimension");
    return i;
  }
  int64_t size(int i) const { return ptr->shape[axis(i)]; }
  int64_t stride(int i) const { return ptr->strides[axis(i)]; }
  DLDevice device() const { return ptr->device; }
  DLDataType dtype() const { return ptr->dtype; }
  uint64_t byte_offset() const { return ptr->byte_offset; }
  ShapeView shape() const { return {ptr->shape, size_t(ndim())}; }
  ShapeView strides() const { return {ptr->strides, size_t(ndim())}; }
  int64_t numel() const {
    int64_t n = 1;
    for (auto dim : shape()) n *= dim;
    return n;
  }
  bool IsContiguous() const {
    int64_t step = 1;
    for (int i=ndim()-1; i>=0; --i) {
      if (!size(i)) return true;
      if (size(i)>1 && stride(i)!=step) return false;
      step *= size(i);
    }
    return true;
  }
  bool is_contiguous() const { return IsContiguous(); }
};

struct Tensor : TensorView {
  std::shared_ptr<DLTensor> owner;
  Tensor() = default;
  explicit Tensor(std::shared_ptr<DLTensor> storage) : TensorView(storage.get()), owner(std::move(storage)) {}
  bool defined() const { return bool(owner); }
  static Tensor FromDLPack(DLManagedTensor* t) {
    return Tensor({&t->dl_tensor, [t](DLTensor*) { if(t->deleter) t->deleter(t); }});
  }
  DLManagedTensor* ToDLPack() const {
    if (!defined()) throw std::invalid_argument("empty kernel tensor");
    struct Holder : DLManagedTensor { Tensor kept; };
    auto* out = new Holder{{*ptr, nullptr, [](DLManagedTensor* m) { delete static_cast<Holder*>(m); }}, *this};
    return out;
  }
  template<class Alloc>
  static Tensor FromNDAlloc(Alloc allocator, ShapeView dims, DLDataType dtype, DLDevice device) {
    struct Storage : DLTensor { Shape sizes, steps; };
    auto t = std::make_shared<Storage>();
    t->sizes.assign(dims.begin(),dims.end());
    t->steps.resize(dims.size());
    int64_t step=1;
    for (size_t i=dims.size();i>0;--i) { t->steps[i-1]=step; step*=dims[i-1]; }
    static_cast<DLTensor&>(*t) = {nullptr, device, int(dims.size()), dtype, t->sizes.data(), t->steps.data(), 0};
    allocator.AllocData(t.get());
    return Tensor(t);
  }
};

struct Context {
  cudaStream_t stream{};
  Tensor (*allocate)(ShapeView, DLDataType, DLDevice) = nullptr;
};
// Entry wrappers install the caller's context even when a DSO has its own TLS.
inline thread_local Context current;
struct Scope {
  Context saved = current;
  explicit Scope(Context c) { current = c; }
  ~Scope() { current = saved; }
};
inline Tensor allocate_tensor(ShapeView dims, DLDataType dtype, DLDevice device) {
  if (!current.allocate) throw std::runtime_error("kernel call needs tensor allocator");
  return current.allocate(dims, dtype, device);
}

using ObjectRef = std::shared_ptr<void>;
struct Views : std::vector<TensorView> {
  Views(const std::vector<Tensor>& tensors) : std::vector<TensorView>(tensors.begin(),tensors.end()) {}
};
struct Planes {
  ObjectRef (*push)(uint32_t,uint32_t,Views,TensorView,intptr_t,uint32_t);
  ObjectRef (*pull)(uint32_t,uint32_t,Views,Views,intptr_t,intptr_t,uint32_t);
  ObjectRef (*create)(ObjectRef,ObjectRef);
  void (*multicast)(ObjectRef,uint32_t);
};
struct Value {
  std::any data;
  Value() = default;
  Value(std::nullptr_t) {}
  Value(std::nullopt_t) {}
  template<class T> Value(T v) {
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T,bool>) data=int64_t(v);
    else if constexpr (std::is_floating_point_v<T>) data=double(v);
    else data=std::move(v);
  }
  template<class T> Value(const std::optional<T>& v) { if(v) *this=Value(*v); }
  template<class T> T cast() const {
    if (auto* p=std::any_cast<T>(&data)) return *p;
    if constexpr (std::is_integral_v<T>) {
      if (auto* p=std::any_cast<int64_t>(&data)) return static_cast<T>(*p);
    } else if constexpr (std::is_floating_point_v<T>) {
      if (auto* p=std::any_cast<double>(&data)) return static_cast<T>(*p);
    } else if constexpr (std::is_same_v<T,TensorView>) {
      if (auto* p=std::any_cast<Tensor>(&data)) return *p;
    }
    throw std::invalid_argument(std::string("kernel expected ")+typeid(T).name()+" got "+data.type().name());
  }
};
template<class T> struct Argument {
  static T get(const Value& v) { return v.cast<T>(); }
};
template<class T> struct Argument<std::optional<T>> {
  static std::optional<T> get(const Value& v) {
    if (!v.data.has_value()) return {};
    return Argument<T>::get(v);
  }
};
template<class T> struct Argument<std::shared_ptr<T>> {
  static std::shared_ptr<T> get(const Value& v) { return std::static_pointer_cast<T>(v.cast<ObjectRef>()); }
};
using Entry = void (*)(Context, const Value*, size_t, Value*);
template<class R, class... A, size_t... I>
void dispatch(R (*fn)(A...), const Value* args, Value* out, std::index_sequence<I...>) {
  if constexpr (std::is_void_v<R>) fn(Argument<std::decay_t<A>>::get(args[I])...);
  else *out = Value(fn(Argument<std::decay_t<A>>::get(args[I])...));
}
template<class R, class... A>
void bind(R (*fn)(A...), Context context, const Value* args, size_t n, Value* out) {
  if (n != sizeof...(A)) throw std::invalid_argument("kernel argument count mismatch");
  Scope scope(context);
  dispatch(fn,args,out,std::index_sequence_for<A...>{});
}
template<class... A> Value invoke(Entry fn, const A&... args) {
  if (!fn) throw std::invalid_argument("missing kernel entry");
  std::array<Value,sizeof...(A)> values{Value(args)...};
  Value result;
  fn(current,values.data(),values.size(),&result);
  return result;
}
} // namespace grid_kernel

#define QVAC_GRID_EXPORT(name, fn) \
  extern "C" __attribute__((visibility("default"))) void qvac_grid_call_##name( \
      grid_kernel::Context context, const grid_kernel::Value* args, size_t n, grid_kernel::Value* result) { \
    grid_kernel::bind(fn, context, args, n, result); \
  }
