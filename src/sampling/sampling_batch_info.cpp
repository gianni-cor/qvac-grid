#ifdef QVAC_GRID_NATIVE_MOE_CUDA
#include "qvac_grid/kernels/native_sampling.h"
#endif
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/utils/confidential_compute.h"
#include "qvac_grid/sampling/torch_sampling.h"
#include "qvac_grid/kernels/grammar_ops.h"

#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {

constexpr std::int64_t kTopKAll = std::int64_t{1} << 30;  // sampling_params TOP_K_ALL

// Host values to the device without waiting for the stream (a pinned copy
// on CUDA devices).
template <typename T>
at::Tensor to_device_async(const std::vector<T>& values, at::ScalarType type,
                           const at::Device& device) {
  at::Tensor host = at::tensor(values, type);
  if (is_pin_memory_available(device)) host = host.pin_memory();
  return host.to(device, /*non_blocking=*/true);
}

// apply_scaling_penalties as the Triton kernel Inductor generates for it
// (qvac_grid.scaling_penalties), whose division ATen's does not reproduce.
void apply_scaling_penalties(at::Tensor& logits, const at::Tensor& scaling,
                             const PackageKernels& kernels) {
  if (logits.scalar_type() != at::kFloat || scaling.scalar_type() != at::kFloat ||
      !logits.is_contiguous() || !scaling.is_contiguous() || logits.sizes() != scaling.sizes())
    throw std::invalid_argument(
        "scaling penalties need contiguous fp32 logits and penalties of one shape");
  const std::int64_t elements = logits.numel();
  if (elements > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("scaling penalties exceed the kernel's 32-bit element index");
  if (elements == 0) return;
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  native_moe::apply_scaling_penalties(logits, scaling);
#else
  // Inductor's autotuned configuration (torch 2.14.1, Triton 3.8.0 on H100:
  // XBLOCK 512, num_warps 8); the kernel is pointwise.
  constexpr std::int64_t kBlock = 512;
  TritonLaunchArgs args;
  args.pointer(logits).pointer(scaling).pointer(logits).integer(elements).constexpr_int(kBlock);
  kernels.launch_triton(
      "qvac_grid_triton_kernels.qvac_grid.scaling_penalties."
      "triton_poi_fused_copy__div_lt_mul_where_0",
      args, "{'num_warps': 8, 'num_stages': 1, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>((elements + kBlock - 1) / kBlock), 1, 1},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(logits.device().index()).stream()));
#endif
}

}  // namespace

SamplingBatchInfo::SamplingBatchInfo(std::span<const SamplingRow> rows,
                                     std::int64_t vocab_size, const at::Device& device,
                                     const BatchedPenalizerOrchestrator* penalizers,
                                     bool enable_deterministic_inference)
    : vocab_size(vocab_size) {
  std::vector<std::int64_t> penalty_rows;
  std::vector<std::int64_t> host_top_ks;
  std::vector<std::int64_t> bias_rows, bias_tokens;
  std::vector<float> bias_values;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    const SamplingRow& r = rows[row];
    params.push_back(r.params);
    host_top_ks.push_back(r.params->top_k);
    grammars.push_back(r.constraint);
    // Normalization turned top_k "all" (-1) into TOP_K_ALL.
    is_all_greedy &= r.params->top_k == 1;
    penalty_rows.push_back(r.penalty_row);
    for (const auto& [token, value] : r.params->logit_bias) {
      if (token < 0 || token >= vocab_size) continue;
      bias_rows.push_back(static_cast<std::int64_t>(row));
      bias_tokens.push_back(token);
      bias_values.push_back(value);
    }
  }
  max_top_k = sampling_max_top_k(host_top_ks);
  if (!is_all_greedy) {
    std::vector<float> temperature_values, top_p_values, min_p_values;
    std::vector<std::int32_t> top_k_values;
    for (const auto* p : params) {
      const bool greedy = p->top_k == 1;
      temperature_values.push_back(greedy ? 1.0F : p->temperature);
      const std::int64_t k = greedy ? 1 : (p->top_k <= 0 ? kTopKAll : p->top_k);
      top_k_values.push_back(static_cast<std::int32_t>(k));
      top_p_values.push_back(p->top_p);
      min_p_values.push_back(p->min_p);
      need_top_k_sampling |= k != kTopKAll;
      need_top_p_sampling |= p->top_p != 1.0F;
      need_min_p_sampling |= p->min_p > 0.0F;
    }
    temperatures = to_device_async(temperature_values, at::kFloat, device).view({size(), 1});
    top_ps = to_device_async(top_p_values, at::kFloat, device);
    top_ks = to_device_async(top_k_values, at::kInt, device);
    min_ps = to_device_async(min_p_values, at::kFloat, device);
    if (enable_deterministic_inference ||
        std::any_of(params.begin(), params.end(), [](auto* p) { return p->seed.has_value(); })) {
      std::vector<std::int64_t> seed_values, position_values;
      for (const SamplingRow& r : rows) {
        if (r.position < 0)
          throw std::invalid_argument("deterministic sampling needs each row's position");
        seed_values.push_back(static_cast<std::int64_t>(r.sampling_seed));
        position_values.push_back(r.position);
      }
      // The same 64 bits, reinterpreted as uint64.
      if (enable_deterministic_inference)
        sampling_seed = to_device_async(seed_values, at::kLong, device).view(at::kUInt64);
      positions = to_device_async(position_values, at::kLong, device);
    }
  }
  if (penalizers) {
    if (penalizers->vocab_size() != vocab_size)
      throw std::invalid_argument("penalizers and sampling batch differ in vocabulary size");
    penalties = penalizers->gather(penalty_rows);
  }
  if (!bias_rows.empty()) {
    logit_bias = at::zeros({size(), vocab_size},
                           at::TensorOptions().device(device).dtype(at::kFloat));
    logit_bias.index_put_({to_device_async(bias_rows, at::kLong, device),
                           to_device_async(bias_tokens, at::kLong, device)},
                          to_device_async(bias_values, at::kFloat, device));
  }
}

void SamplingBatchInfo::apply_logits_bias(at::Tensor& logits,
                                          const PackageKernels& kernels) const {
  if (logits.size(0) != size() || logits.size(1) != vocab_size)
    throw std::invalid_argument("logits do not match the sampling batch");
  // The additive penalizers accumulated into zeros (their order does not
  // change the sum), added; then the scaling ones.
  if (penalties.frequency.defined() || penalties.min_new.defined() ||
      penalties.presence.defined()) {
    at::Tensor additive = at::zeros({size(), vocab_size}, logits.options().dtype(at::kFloat));
    if (penalties.frequency.defined()) additive.sub_(penalties.frequency);
    if (penalties.min_new.defined()) additive.add_(penalties.min_new);
    if (penalties.presence.defined()) additive.sub_(penalties.presence);
    logits.add_(additive);
  }
  if (penalties.scaling.defined()) apply_scaling_penalties(logits, penalties.scaling, kernels);
  // The grammar vocab mask: fill one pinned batch, preserving unrestricted
  // rows for missing and terminated grammars.
  if (std::any_of(grammars.begin(), grammars.end(),
                  [](auto* g) { return g && !g->terminated(); })) {
    at::Tensor mask = allocate_token_bitmask(vocab_size, size(), logits.device());
    for (std::int64_t row = 0; row < size(); ++row) {
      TokenConstraint* grammar = grammars[static_cast<std::size_t>(row)];
      if (grammar && !grammar->terminated()) {
        at::Tensor values = mask.select(0, row);
        grammar->fill_bitmask_cpu(values);
      }
    }
    apply_token_bitmask_inplace(logits, mask.to(logits.device(), true), kernels);
  }
  if (logit_bias.defined()) logits.add_(logit_bias);
}

// Row j predicts the token after candidates[0..j]. Advance private copies
// of the gathered state so rejected proposals never enter the next round.
void SamplingBatchInfo::apply_chain_penalties(at::Tensor& logits, const at::Tensor& candidates,
                                             const PackageKernels& kernels) const {
  if (chain_prefix_lengths.empty()) return;
  TORCH_CHECK(candidates.dim() == 2 && candidates.size(0) == size() &&
              logits.dim() == 2 && logits.size(0) == candidates.numel() &&
              logits.size(1) == vocab_size && chain_prefix_lengths.size() == params.size());
  const auto tokens = candidates.to(at::kLong);
  const auto width = tokens.size(1);
  auto rows = logits.view({size(), width, vocab_size});
  auto values = [&](auto member) {
    std::vector<float> host;
    for (auto* p : params) host.push_back(p->*member);
    return to_device_async(host, at::kFloat, logits.device()).view({size(), 1});
  };
  using Params = ResolvedSamplingParameters;
  at::Tensor frequency, presence, scaling, increment, present, scale;
  if (penalties.frequency.defined()) {
    frequency = penalties.frequency.clone();
    increment = values(&Params::frequency_penalty);
  }
  if (penalties.presence.defined()) {
    presence = penalties.presence.clone();
    present = values(&Params::presence_penalty);
  }
  if (penalties.scaling.defined()) {
    scaling = penalties.scaling.clone();
    scale = values(&Params::repetition_penalty);
  }
  at::Tensor remaining;
  if (penalties.min_new.defined()) {
    std::vector<std::int64_t> host;
    for (std::size_t i = 0; i < params.size(); ++i)
      host.push_back(static_cast<std::int64_t>(params[i]->min_new_tokens) - chain_prefix_lengths[i]);
    remaining = to_device_async(host, at::kLong, logits.device()).view({size(), 1});
  }
  for (std::int64_t j = 0; j < width; ++j) {
    auto ids = tokens.narrow(1, j, 1);
    auto row = rows.select(1, j);
    if (frequency.defined() || presence.defined() || remaining.defined()) {
      auto additive = at::zeros({size(), vocab_size}, logits.options().dtype(at::kFloat));
      if (frequency.defined()) additive.sub_(frequency.scatter_add_(1, ids, increment));
      if (remaining.defined()) additive.add_(at::where(remaining > j + 1, penalties.min_new, 0.0));
      if (presence.defined()) additive.sub_(presence.scatter_(1, ids, present));
      row.add_(additive);
    }
    if (scaling.defined()) {
      scaling.scatter_(1, ids, scale);
      auto contiguous = row.contiguous();
      apply_scaling_penalties(contiguous, scaling, kernels);
      if (!contiguous.is_same(row)) row.copy_(contiguous);
    }
  }
}

void SamplingBatchInfo::apply_penalties_and_bias(at::Tensor& logits, std::int64_t repeat,
                                                 const PackageKernels& kernels) const {
  if (repeat < 1 || logits.size(0) != size() * repeat || logits.size(1) != vocab_size)
    throw std::invalid_argument("verify logits do not match the batch and draft tokens");
  const at::Tensor rows = logits.view({size(), repeat, vocab_size});
  // Additive: zeros - cumulated frequency - cumulated presence + the
  // min_new_tokens stop mask, repeated over each request's rows and added.
  if (penalties.frequency.defined() || penalties.presence.defined() ||
      penalties.min_new.defined()) {
    at::Tensor additive =
        at::zeros({size(), vocab_size}, logits.options().dtype(at::kFloat));
    if (penalties.frequency.defined()) additive.sub_(penalties.frequency);
    if (penalties.presence.defined()) additive.sub_(penalties.presence);
    if (penalties.min_new.defined()) additive.add_(penalties.min_new);
    rows.add_(additive.unsqueeze(1));
  }
  // Scaling: repeat_interleave, then applied.
  if (penalties.scaling.defined())
    apply_scaling_penalties(logits, penalties.scaling.repeat_interleave(repeat, 0), kernels);
  if (logit_bias.defined()) rows.add_(logit_bias.unsqueeze(1));
}

}  // namespace qvac_grid
