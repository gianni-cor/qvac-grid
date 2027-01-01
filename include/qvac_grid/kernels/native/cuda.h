#pragma once
#include "entry.h"

inline bool operator==(DLDataType a, DLDataType b) {
  return a.code==b.code && a.bits==b.bits && a.lanes==b.lanes;
}
inline bool operator!=(DLDataType a, DLDataType b) { return !(a==b); }
inline std::ostream& operator<<(std::ostream& out, DLDataType type) {
  return out << "dtype(" << int(type.code) << ',' << int(type.bits) << ',' << type.lanes << ')';
}

namespace grid_kernel {
struct Failure {
  std::ostringstream message;
  ~Failure() noexcept(false) { throw std::runtime_error(message.str()); }
};
class CUDADeviceGuard {
  int previous;
 public:
  explicit CUDADeviceGuard(int dev) {
    if (cudaGetDevice(&previous)!=cudaSuccess || (dev!=previous && cudaSetDevice(dev)!=cudaSuccess))
      throw std::runtime_error("CUDA device selection failed");
  }
  ~CUDADeviceGuard() { cudaSetDevice(previous); }
};
}
#define GRID_CHECK(expr) if (expr) {} else grid_kernel::Failure().message << #expr << " "
#define GRID_CHECK_EQ(a,b) GRID_CHECK((a)==(b))
#define GRID_CHECK_NE(a,b) GRID_CHECK((a)!=(b))
#define GRID_CHECK_LT(a,b) GRID_CHECK((a)<(b))
#define GRID_CHECK_LE(a,b) GRID_CHECK((a)<=(b))
#define GRID_CHECK_GT(a,b) GRID_CHECK((a)>(b))
#define GRID_CHECK_GE(a,b) GRID_CHECK((a)>=(b))
#define GRID_THROW(kind) grid_kernel::Failure().message
