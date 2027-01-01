#pragma once

#include "qvac_grid/sampling/sampling_batch_info.h"

#include <algorithm>
#include <tuple>

namespace qvac_grid {

// The internal token/value arrays carry each row's top-k first, followed by
// the requested IDs in caller order. Only the HTTP formatter splits them.
inline std::int64_t logprob_columns(const ResolvedSamplingParameters& p) {
  return p.return_logprobs ? p.top_logprobs + p.token_ids_logprob.size() : 0;
}

inline std::tuple<at::Tensor, at::Tensor> select_logprobs(
    const at::Tensor& logprobs, const SamplingBatchInfo* info,
    std::int64_t width, std::int64_t columns) {
  if (!info || std::none_of(info->params.begin(), info->params.end(),
          [](auto* p) { return !p->token_ids_logprob.empty(); }))
    return logprobs.topk(columns, -1);

  std::vector<at::Tensor> indices;
  for (std::int64_t i = 0; i < info->size(); ++i) {
    const auto& p = *info->params[i];
    auto rows = logprobs.narrow(0, i * width, width);
    auto ids = at::zeros({width, columns}, rows.options().dtype(at::kLong));
    if (p.return_logprobs && p.top_logprobs)
      ids.narrow(1, 0, p.top_logprobs).copy_(std::get<1>(rows.topk(p.top_logprobs, -1)));
    if (p.return_logprobs && !p.token_ids_logprob.empty()) {
      std::vector<std::int64_t> selected(p.token_ids_logprob.begin(), p.token_ids_logprob.end());
      ids.narrow(1, p.top_logprobs, selected.size()).copy_(at::tensor(selected, at::kLong));
    }
    indices.push_back(ids);
  }
  auto ids = at::cat(indices);
  return {logprobs.gather(1, ids), ids};
}

}  // namespace qvac_grid
