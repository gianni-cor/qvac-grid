#pragma once

#include <cstdint>
#include <optional>

namespace qvac_grid {
struct HummingRouting {
  // Package defaults. Native plans select these bounds at weight loading.
  int min_slots = 33, slots = 4096, experts = 64, wide_slots = 2048, wide_experts = 256;
  enum class Kernel { sort, mapped, wide };
  constexpr Kernel select(std::int64_t count, std::int64_t local) const {
    // At small counts the reference sort is unstable. Preserve its order.
    if (count < min_slots) return Kernel::sort;
    if (count <= slots && local <= experts) return Kernel::mapped;
    if (count <= wide_slots && local <= wide_experts) return Kernel::wide;
    return Kernel::sort;
  }
};

// The dispatcher knows the local count in eager execution. Capture uses a
// common estimate so graph replay can accept a different expert distribution.
inline std::int64_t humming_grouped_rows(std::int64_t slots, std::int64_t owners,
                                        std::optional<std::int64_t> local) {
  return local ? *local : slots / owners + (slots % owners != 0);
}
}  // namespace qvac_grid
