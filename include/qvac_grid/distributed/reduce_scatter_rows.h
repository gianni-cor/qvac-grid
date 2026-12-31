#pragma once
#include "qvac_grid/distributed/nccl_group.h"

#include <algorithm>
#include <numeric>
#include <span>

namespace qvac_grid {
// Sum rank-major rows in the group's size-invariant order. Each rank
// participates in the same chunks, even if it owns no output rows.
// The caller owns the partials and may pass a truncated local slot.
inline bool reduce_scatter_ordered_rows(NcclGroup& group, at::Tensor& local,
                                        const at::Tensor& partials,
                                        std::span<const std::int64_t> sizes) {
  const auto limit = group.size_invariant_all_reduce_bytes();
  const std::int64_t row_bytes = partials.size(1) * partials.element_size();
  if (!partials.is_contiguous() || row_bytes <= 0 || row_bytes % 16 || limit < row_bytes)
    return false;
  const auto rank = group.rank();
  TORCH_CHECK(static_cast<std::int64_t>(sizes.size()) == group.world_size() &&
                  std::accumulate(sizes.begin(), sizes.end(), std::int64_t{0}) == partials.size(0) &&
                  local.size(0) <= sizes[rank] && local.size(1) == partials.size(1),
              "rank-ordered reduce-scatter requires matching row slots");
  const auto start = std::accumulate(sizes.begin(), sizes.begin() + rank, std::int64_t{0});
  const auto chunk = limit / row_bytes;
  for (std::int64_t offset = 0; offset < partials.size(0); offset += chunk) {
    const auto count = std::min(chunk, partials.size(0) - offset);
    std::vector<at::Tensor> part{partials.narrow(0, offset, count)};
    group.all_reduce_sum(part);
    const auto first = std::max(offset, start);
    const auto end = std::min(offset + count, start + local.size(0));
    if (end > first)
      local.narrow(0, first - start, end - first).copy_(part.front().narrow(0, first - offset, end - first));
  }
  return true;
}

// The caller transfers ownership of partials for this collective. The result
// aliases its rank-major receive slot, so the global partials are consumed.
inline at::Tensor reduce_scatter_owned_rows(NcclGroup& group, at::Tensor partials) {
  const auto world = group.world_size();
  TORCH_CHECK(partials.dim() == 2 && partials.is_contiguous() && partials.size(0) % world == 0,
              "in-place reduce-scatter requires equal contiguous row slots");
  const auto rows = partials.size(0) / world;
  auto local = partials.narrow(0, group.rank() * rows, rows);
  group.reduce_scatter_tensor(local, partials);
  return local;
}
}  // namespace qvac_grid
