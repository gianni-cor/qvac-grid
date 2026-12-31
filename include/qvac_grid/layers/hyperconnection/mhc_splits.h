#pragma once

#include <algorithm>
#include <cstdint>

namespace qvac_grid {

inline std::int64_t mhc_pre_num_splits(std::int64_t num_tokens,
                                            std::int64_t hc_hidden_size,
                                            std::int64_t multiprocessor_count) {
  // The split count is
  //   max(1, min(n_sms // max(grid, 1), num_block_k // 4))
  constexpr std::int64_t kBlockM = 64;
  constexpr std::int64_t kBlockK = 64;
  const std::int64_t grid = (num_tokens + kBlockM - 1) / kBlockM;
  const std::int64_t num_block_k = (hc_hidden_size + kBlockK - 1) / kBlockK;
  return std::max<std::int64_t>(
      1, std::min<std::int64_t>(
             multiprocessor_count / std::max<std::int64_t>(grid, 1),
             num_block_k / 4));
}

}  // namespace qvac_grid
