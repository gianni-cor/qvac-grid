#pragma once
#include <ATen/core/Tensor.h>

namespace qvac_grid::native_moe {
// The callers validate contiguous tensors on the same CUDA device.
void apply_scaling_penalties(at::Tensor& logits, const at::Tensor& scaling);
void apply_token_mask(at::Tensor& logits, const at::Tensor& mask);
}  // namespace qvac_grid::native_moe
