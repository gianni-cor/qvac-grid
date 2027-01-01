#pragma once

namespace qvac_grid::native_moe {
namespace {
__device__ __forceinline__ void hc_copy(int4* dst, const int4* src, bool valid) {
  unsigned addr = __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
}  // namespace
}  // namespace qvac_grid::native_moe
