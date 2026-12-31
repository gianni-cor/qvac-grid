#include "qvac_grid/kernels/reject_sampling.h"

#include <limits>

using qvac_grid::sample_contiguous_chain;

int main() {
  // A proposal is accepted iff q is valid and u*q < p. A rejection
  // terminates the chain even when every later candidate would pass.
  const auto candidates = at::tensor({0L, 1L, 2L}, at::kLong).repeat({5, 1});
  auto target = at::tensor({0.25f, 0.25f, 0.5f, 0.5f, 0.25f, 0.25f, 0.5f, 0.5f, 0.f})
                    .view({1, 3, 3}).repeat({5, 1, 1});
  auto draft = at::tensor({0.f, 0.5f, 0.5f, 0.25f, 0.25f, 0.5f})
                   .view({1, 2, 3}).repeat({5, 1, 1});
  auto draws = at::tensor({0.25f, 0.25f, 0.5f, 0.f, 0.f, 0.8f, 0.f, 0.f, 1.f, 0.f})
                   .view({5, 2});
  const auto final = at::tensor({0.5f, 0.f, 0.75f, 0.9f, 0.f});
  draft[3][0][1].fill_(std::numeric_limits<float>::quiet_NaN());
  draft[4][0].copy_(target[4][0]);
  auto [count, bonus] = sample_contiguous_chain(candidates, target, draft, draws, final);
  TORCH_CHECK(count.scalar_type() == at::kInt && bonus.scalar_type() == at::kLong);
  TORCH_CHECK(count.equal(at::tensor({2, 0, 1, 0, 0}, at::kInt)));
  // Full acceptance samples the last target row with strict CDF > draw.
  // NaN proposal mass becomes zero. A zero residual selects the last ID.
  TORCH_CHECK(bonus.equal(at::tensor({1, 0, 0, 1, 2}, at::kLong)));

  // Stratified draws exercise the full distribution with an exact oracle.
  // q=(1/2,1/2), p=(1/4,3/4). Half of proposals of ID 0 are rejected
  // and replaced with ID 1. All proposals of ID 1 are accepted.
  auto ids = at::arange(200, at::kLong).remainder(2);
  auto chain = at::stack({at::zeros_like(ids), ids}, 1);
  auto p = at::tensor({0.25f, 0.75f}).repeat({200, 2, 1});
  auto q = at::full({200, 1, 2}, 0.5f);
  auto u = (at::arange(100, at::kFloat) + 0.5f).repeat_interleave(2).view({200, 1}) / 100;
  auto [accepted, replacement] = sample_contiguous_chain(chain, p, q, u, u.flatten());
  auto first = at::where(accepted.ne(0), ids, replacement);
  TORCH_CHECK(first.eq(0).sum().item<int>() == 50 && first.eq(1).sum().item<int>() == 150);
}
