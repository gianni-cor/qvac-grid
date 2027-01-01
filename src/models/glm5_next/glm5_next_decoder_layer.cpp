#ifdef QVAC_GRID_NATIVE_MOE_CUDA
#include "native_shapes.h"
#endif
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <algorithm>
#include <array>
#include <functional>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <numeric>

namespace qvac_grid {
namespace {
std::int64_t ffn_fusion_limit(std::int64_t width) {
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  const auto* policy = native_shapes::mhc(width);
  if (!policy) throw std::invalid_argument("Missing native GLM mHC profile");
  return policy->ffn_rows;
#else
  return 16;
#endif
}

template <class Project>
at::Tensor local_projection(const at::Tensor& rows, const Glm5NextGatherHook* hook, Project project) {
  if (!hook || !hook->split_linear) return project(rows);
  std::vector<at::Tensor> outputs;
  std::int64_t first = 0;
  for (auto n : hook->ffn_segments) {
    outputs.push_back(project(rows.narrow(0, first, n)));
    first += n;
  }
  return at::cat(outputs);
}
}  // namespace
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
void Glm5NextGatherHook::prepare_prefill(const ForwardBatch& b, NcclGroup& group, std::int64_t hidden) {
  clear_prefill();
  if (!b.is_extend_in_batch || b.prefill_cuda_graph_num_tokens || !b.global_num_tokens_cpu) return;
  const auto& counts = *b.global_num_tokens_cpu;
  if (b.global_dp_buffer_len <= 1) return;
  const auto* policy = native_shapes::mhc(hidden);
  if (!policy) throw std::invalid_argument("Missing native GLM mHC profile");
  const auto reduction = [policy](std::int64_t n) {
    if (n > policy->ffn_rows) return std::int64_t{0};
    return std::int64_t(n < policy->switch_rows ? policy->small_splits : policy->splits);
  };
  const auto local = counts.at(group.rank());
  if (b.extend_seq_lens_cpu && local) {
    std::int64_t remaining = local;
    std::int64_t row = 0;
    for (auto n : *b.extend_seq_lens_cpu) {
      if (row++ == b.num_prefill_reqs && b.num_prefill_reqs > 0 && !is_decode(b.logical_forward_mode()))
        decode_start = local - remaining;
      if (!n) continue;
      ffn_segments.push_back(n);
      remaining -= n;
    }
    if (remaining < 0) throw std::invalid_argument("GLM request lengths exceed the local shard");
    if (remaining > 0) ffn_segments.push_back(remaining);
    split_mhc = decode_start >= 0 || std::any_of(ffn_segments.begin(), ffn_segments.end(),
        [&](auto n) { return reduction(n) != reduction(local); });
    split_linear = local >= nvfp4_marlin_tile_rows && ffn_segments.size() > 1 &&
        std::any_of(ffn_segments.begin(), ffn_segments.end(),
            [](auto n) { return n % nvfp4_marlin_tile_rows != 0; });
  }

  // Only single-token prefills use GEMV. A one-row shard may also
  // contain decode work when another rank is extending its prompt.
  const auto& logits = b.global_num_tokens_for_logprob_cpu.value();
  const auto& live = b.original_global_num_tokens_cpu ? *b.original_global_num_tokens_cpu : counts;
  const bool ambiguous = std::any_of(logits.begin(), logits.end(), [](auto n) { return n > 1; }) ||
      std::find(live.begin(), live.end(), 1) != live.end() ||
      (b.dp_padding_mode == DpPaddingMode::MAX_LEN && !b.original_global_num_tokens_cpu);
  if (!ambiguous) return;
  std::vector<std::uint8_t> mask(*std::max_element(counts.begin(), counts.end()));
  enum : std::uint8_t { vector_prompt = 1, decode = 2 };
  if (is_decode(b.logical_forward_mode())) {
    std::fill_n(mask.begin(), local, decode);
  } else if (b.extend_seq_lens_cpu) {
    std::int64_t first = 0;
    for (auto n : *b.extend_seq_lens_cpu) {
      if (n == 1) mask.at(first) = decode_start >= 0 && first >= decode_start ? decode : vector_prompt;
      first += n;
    }
  }
  const auto masks = group.all_gather_bytes(mask);
  std::int64_t offset = 0;
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    const auto& shard = masks.at(rank);
    if (counts[rank] && shard[0] == decode) {
      router.decode_ranges.emplace_back(offset, counts[rank]);
    } else {
      for (std::int64_t j = 0; j < counts[rank]; ++j) {
        if (shard[j] == vector_prompt) router.vector_rows.push_back(offset + j);
        if (shard[j] == decode) {
          auto start = j;
          while (j + 1 < counts[rank] && shard[j + 1] == decode) ++j;
          router.decode_ranges.emplace_back(offset + start, j + 1 - start);
        }
      }
    }
    offset += counts[rank];
  }
  if (!router.decode_ranges.empty()) router.decode_policy.emplace();
}
#endif
Glm5NextDecoderLayer::Glm5NextDecoderLayer(ModelWeights& weights,
    const Glm5NextConfig& config, const QuantizationConfig* quant,
    std::int64_t fused_shared_experts, const std::string& prefix, int64_t layer,
    PackageKernels& kernels, const at::Device& device, int64_t rank, int64_t tp,
    Branch attention,
    std::string moe_backend, std::optional<c10::cuda::CUDAStream> alt_stream, int64_t ep_size,
    bool local_shared_experts)
    : alt_stream_(alt_stream), hidden_(config.integer("hidden_size")), hc_(config.integer("hc_mult")),
      terminal_(layer == config.integer("num_hidden_layers")-1),
      attention_(std::move(attention)), kernels_(&kernels),
      eps_(config.text_config().at("rms_norm_eps").number()),
      tuning_(json::parse("{}")) {
  config.validate_tensor_parallel_size(tp);
  const auto& c = config.text_config().object();
  if (!c.at("mhc").boolean() || layer < 0 || layer >= config.integer("num_hidden_layers") ||
      !attention_)
    throw std::invalid_argument("GLM decoder requires mHC and attention compute");
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device.index()));
  const auto bf = at::TensorOptions().device(device).dtype(at::kBFloat16);
  const auto fp = bf.dtype(at::kFloat);
  const auto width = (2+hc_)*hc_;
  const MhcParams params{hc_,hidden_,c.at("rms_norm_eps").number(),c.at("hc_eps").number(),
      2.0,config.integer("hc_sinkhorn_iters")};
  auto backend = make_package_mhc_kernels(kernels);
  // Attention (the caller) is constructed first, then MLP, norms and mHC
  // parameters. Preserve that order before the allocator is profiled.
  if (config.is_sparse_layer(layer))
    moe_ = std::make_unique<Glm5NextMoE>(weights,config,quant,fused_shared_experts,prefix+".mlp",layer,kernels,device,rank,tp,moe_backend,alt_stream,ep_size,local_shared_experts);
  else
    dense_ = std::make_unique<DenseGatedMlp>(weights,quant,prefix+".mlp",hidden_,
        config.integer("intermediate_size"),false,kernels,tuning_,device,
        local_shared_experts ? 0 : rank,local_shared_experts ? 1 : tp,
        c.at("swiglu_limit").is_null() ? std::nullopt : std::optional<double>(c.at("swiglu_limit").number()));
  attn_norm_ = at::empty({hidden_},bf); ffn_norm_ = at::empty({hidden_},bf);
  weights.add(prefix+".input_layernorm.weight",attn_norm_);
  weights.add(prefix+".post_attention_layernorm.weight",ffn_norm_);
  for (const auto& kind : {std::string("attn"),std::string("ffn")}) {
    auto base = at::empty({width},fp), scale = at::empty({3},fp);
    auto fn = at::empty({width,hc_*hidden_},fp);
    weights.add(prefix+".hc_"+kind+"_fn",fn);
    weights.add(prefix+".hc_"+kind+"_scale",scale);
    weights.add(prefix+".hc_"+kind+"_base",base);
    auto m = std::make_unique<MHC>(fn,scale,base,params,sms,backend);
    (kind == "attn" ? attn_mhc_ : ffn_mhc_) = std::move(m);
  }
}
MhcPreOutput Glm5NextDecoderLayer::read_attention(const at::Tensor& streams) const {
  return attn_mhc_->pre(streams.view({streams.size(0),hc_,hidden_}),attn_norm_);
}
MhcBoundaryOutput Glm5NextDecoderLayer::read_ffn(const at::Tensor& output,
    const at::Tensor& residual, const MhcPreOutput& coefficients) const {
  auto r = residual.view({residual.size(0),hc_,hidden_});
  if (output.size(0) > 0 && output.size(0) <= ffn_fusion_limit(hidden_))
    return ffn_mhc_->fused_post_pre(output,r,coefficients.post,coefficients.combine,ffn_norm_);
  auto next = attn_mhc_->hc_post(output,r,coefficients.post,coefficients.combine);
  return {next,ffn_mhc_->pre(next,ffn_norm_)};
}
at::Tensor Glm5NextDecoderLayer::feed_forward(const at::Tensor& input) {
  if (moe_) return moe_->forward(input);
  // A local dense layer (no gather) can see an idle shard.
  if (!input.size(0)) return at::empty_like(input);
  return local_projection(input, gather_hook_.get(),
      [&](const at::Tensor& rows) { return dense_->forward(rows); });
}
at::Tensor Glm5NextDecoderLayer::finish_ffn(const at::Tensor& output,
    const MhcBoundaryOutput& state) const {
  auto streams = ffn_mhc_->hc_post(output,state.residual,state.pre.post,state.pre.combine);
  return terminal_ ? streams.mean(1) : streams.flatten(1);
}
void Glm5NextDecoderLayer::bind_stages(layer_boundary::LayerStack& stack,
    bool sparse, bool next_sparse, bool attention_over_tp, int rank, int size) {
  using namespace layer_boundary;
  if (attn_boundary_) throw std::logic_error("GLM decoder stages already bound");
  const auto pre = [this](const MHC* mhc, at::Tensor weight) -> MHCState::Pre {
    return [this, mhc, weight](at::Tensor streams, const ReadNorm& norm) {
      auto p = mhc->pre(streams.view({streams.size(0),hc_,hidden_}), norm ? weight : at::Tensor{});
      return MHCState::PreOutput{p.layer_input,p.combine,p.post,true};
    };
  };
  const auto post = [this](at::Tensor h, at::Tensor r, at::Tensor comb, at::Tensor scale) {
    return attn_mhc_->hc_post(h,r.view({r.size(0),hc_,hidden_}),scale,comb).flatten(1);
  };
  const auto fused = [this](at::Tensor h, at::Tensor r, at::Tensor comb,
      at::Tensor scale, const ReadNorm& norm) -> std::optional<MHCState::FusedOutput> {
    if (gather_hook_ && gather_hook_->split_mhc) {
      // A packed batch can cross either the split-K or fusion boundary.
      // Keep the fused and unfused readouts in their serial row classes.
      std::vector<at::Tensor> inputs, combines, posts, residuals;
      std::int64_t first = 0;
      for (auto n : gather_hook_->ffn_segments) {
        const auto slice = [&](const at::Tensor& t) { return t.narrow(0, first, n); };
        std::optional<ForwardFlagScope> decode;
        if (gather_hook_->decode_start >= 0 && first >= gather_hook_->decode_start)
          decode.emplace(&ForwardContext::is_prefill, false);
        auto value = read_ffn(slice(h), slice(r), {{}, slice(scale), slice(comb)});
        inputs.push_back(value.pre.layer_input);
        combines.push_back(value.pre.combine);
        posts.push_back(value.pre.post);
        residuals.push_back(value.residual.flatten(1));
        first += n;
      }
      return MHCState::FusedOutput{{at::cat(inputs), at::cat(combines), at::cat(posts), true},
          at::cat(residuals)};
    }
    if (h.size(0) > ffn_fusion_limit(hidden_)) return {};
    auto value=ffn_mhc_->fused_post_pre(h,r.view({r.size(0),hc_,hidden_}),scale,comb,
        norm ? ffn_norm_ : at::Tensor{});
    return MHCState::FusedOutput{{value.pre.layer_input,value.pre.combine,value.pre.post,true},
        value.residual.flatten(1)};
  };
  residual_=std::make_shared<MHCState>(hc_,pre(attn_mhc_.get(),attn_norm_),
      pre(ffn_mhc_.get(),ffn_norm_),post,fused,terminal_,rank,size);
  auto ops=residual_->residual_ops();
  auto attn=attention_declaration(); attn.read=ops.attn_readout; attn.update=ops.attn_update;
  attn.tp_group=attention_over_tp ? SumGroup::TP : SumGroup::ATTN_TP;
  auto ffn=ffn_declaration(); ffn.sparse=sparse; ffn.read=ops.ffn_readout; ffn.update=ops.ffn_update;
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  if (moe_ && moe_->local_shared() && !moe_->prequantizes()) {
    // Bind the local branch to this invocation. The FFN exit returns the
    // reduced routed rows before applying the mHC residual update.
    auto update = std::make_shared<ResidualUpdate>(*ffn.update);
    update->bind = [post = ffn.update](ForwardBatch&, const std::any& context) -> Update {
      if (!context.has_value()) return post;
      auto bound = std::make_shared<ResidualUpdate>(*post);
      bound->update = [post, shared = std::any_cast<at::Tensor>(context)](at::Tensor h, at::Tensor r) {
        TORCH_CHECK(h.sizes() == shared.sizes(), "GLM shared and routed rows must match");
        return post->update(h.add_(shared), r);
      };
      return bound;
    };
    ffn.update = std::move(update);
  }
#endif
  const auto norm = [this](at::Tensor weight) -> ReadNorm {
    return [this,weight](at::Tensor h,at::Tensor,const ReadOptions&) -> ReadResult {
      return {rms_norm(*kernels_,h,weight,eps_),h};
    };
  };
  auto stages=stack.append_stages({{declare_attn(attn),norm(attn_norm_),{}},
      {declare_ffn(ffn,next_sparse),norm(ffn_norm_),{}}});
  attn_boundary_=stages[0]; ffn_boundary_=stages[1];
}
void Glm5NextDecoderLayer::bind_local_moe(std::shared_ptr<NcclGroup> tp,
    std::shared_ptr<Glm5NextGatherHook> gather, std::shared_ptr<DpPackedRowGather> packed,
    std::shared_ptr<DpRowTransport> returns) {
  if (!tp || !gather) throw std::invalid_argument("GLM local shared experts need the TP group and gather hook");
  tp_group_ = std::move(tp); gather_hook_ = std::move(gather);
  packed_gather_ = std::move(packed);
  returns_ = std::move(returns);
}
struct Glm5NextDecoderLayer::LocalMoe {
  at::Tensor rows, shared;
  std::optional<at::cuda::CUDAEvent> shared_done;
  std::int64_t first = 0;
  bool shared_on_gathered = false;
  std::optional<Glm5NextMoE::Prequantized> prequantized;
  at::Tensor stage;  // The return's staging memory for the experts' output.
};
at::Tensor Glm5NextDecoderLayer::gather_local_moe(const at::Tensor& rows, ForwardBatch& batch,
    const Glm5NextGatherHook::Gather& gather, LocalMoe& local) const {
  const bool captured = get_is_capture_mode();
  bool overlap = captured;
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  // Eager prefill can also overlap the local shared expert with the
  // full activation gather. Breakable captures must stay on one stream.
  overlap |= batch.is_extend_in_batch && !moe_->prequantizes();
#endif
  const auto compute_shared = [&](std::int64_t live) {
    if (live == 0) return;
    local.rows = rows.narrow(0, 0, live).contiguous();
    const auto shared = [&] {
      return local_projection(local.rows, gather_hook_.get(),
          [&](const at::Tensor& part) { return moe_->shared(part); });
    };
    if (alt_stream_ && overlap && !BreakableCudaGraph::active()) {
      // Beside the gather, router and routed experts; joined before its sum.
      at::cuda::CUDAEvent fork;
      fork.record(c10::cuda::getCurrentCUDAStream(rows.device().index()));
      fork.block(*alt_stream_);
      c10::cuda::CUDAStreamGuard guard(*alt_stream_);
      local.shared = shared();
      local.shared_done.emplace();
      local.shared_done->record(*alt_stream_);
    } else {
      local.shared = shared();
    }
  };
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
  // The shared branch stays on the attention shard, including compact
  // verification where the live global offsets change on every replay.
  if (!moe_->prequantizes()) {
    compute_shared(rows.size(0));
    return gather(rows, batch);
  }
#endif
  // Every rank takes the same branches: they read the synchronized counts and
  // the capture mode, never this rank's own row count.
  const auto world = static_cast<std::int64_t>(tp_group_->world_size());
  const auto total = batch.global_dp_buffer_len;
  std::vector<std::int64_t> sizes;
  if (batch.dp_padding_mode == DpPaddingMode::MAX_LEN) {
    if (total % world == 0) sizes.assign(world, total / world);
  } else if (!captured && batch.global_num_tokens_cpu) {
    const auto& counts = *batch.global_num_tokens_cpu;
    if (static_cast<std::int64_t>(counts.size()) == world &&
        std::accumulate(counts.begin(), counts.end(), std::int64_t{0}) == total) sizes = counts;
  }
  if (sizes.empty() || total <= 0) {
    // A compact verify graph moves row ownership on each replay: one rank
    // contributes the shared expert of every gathered row.
    local.shared_on_gathered = true;
    return gather(rows, batch);
  }
  const auto rank = tp_group_->rank();
  const auto count = sizes[rank];
  local.first = std::accumulate(sizes.begin(), sizes.begin() + rank, std::int64_t{0});
  compute_shared(std::min(rows.size(0), count));
  const bool packed = packed_gather_ && batch.dp_padding_mode == DpPaddingMode::MAX_LEN && packed_gather_->fits(count);
  const bool large_extend = batch.is_extend_in_batch &&
      total * hidden_ * static_cast<std::int64_t>(rows.element_size()) > tp_group_->size_invariant_all_reduce_bytes();
  if (!moe_->prequantizes() || !(large_extend || packed)) return gather(rows, batch);
  // Gather the rows as the experts quantize them, with the experts each rank's
  // router picked for its own rows: equal slots in one exchange.
  const auto padded = std::max<std::int64_t>(count, 1);
  const auto shard = rows.size(0) >= padded ? rows.narrow(0, 0, padded).contiguous()
      : rows.size(0) ? at::constant_pad_nd(rows, {0, 0, 0, padded - rows.size(0)})
                     : at::zeros({padded, hidden_}, rows.options());
  // The FP8 scales travel as the experts take them where the slot allows it.
  const bool by_group = packed && moe_->scales_by_group() && DpPackedRowGather::groups_fit(padded, sizeof(float));
  const auto mine = moe_->prequantize(shard, by_group);
  if (packed) {
    const auto all = (*packed_gather_)({mine.values.contiguous(), mine.scales.contiguous(),
                                        mine.ids.contiguous(), mine.weights.contiguous()}, by_group ? 1 : -1);
    local.prequantized = Glm5NextMoE::Prequantized{all[0], all[1], all[2], all[3], by_group};
    if (returns_) local.stage = returns_->stage(count);
    return rows;
  }
  const auto move = [&](const at::Tensor& part) {
    const auto bytes = part.narrow(0, 0, count);
    auto all = at::empty({total, bytes.size(1)}, bytes.options());
    tp_group_->all_gatherv(all, bytes, sizes);
    return all;
  };
  const auto raw = [](const at::Tensor& part) { return part.contiguous().view(at::kByte); };
  const auto values = move(raw(mine.values));
  // One collective for the small columns, widest element first.
  const std::array<at::Tensor, 3> small{raw(mine.ids), raw(mine.scales), raw(mine.weights)};
  const auto rest = move(at::cat({small[0], small[1], small[2]}, 1));
  std::int64_t at_byte = 0;
  const auto take = [&](std::size_t i, const at::Tensor& like) {
    const auto part = rest.narrow(1, at_byte, small[i].size(1)).contiguous();
    at_byte += small[i].size(1);
    return part.view(like.scalar_type());
  };
  const auto ids = take(0, mine.ids), scales = take(1, mine.scales), weights = take(2, mine.weights);
  local.prequantized = Glm5NextMoE::Prequantized{values.view(mine.values.scalar_type()), scales, ids, weights};
  if (returns_ && batch.dp_padding_mode == DpPaddingMode::MAX_LEN &&
      std::adjacent_find(sizes.begin(), sizes.end(), std::not_equal_to<>()) == sizes.end())
    local.stage = returns_->sparse_stage(count, mine.ids, moe_->experts_per_rank());
  return rows;
}
at::Tensor Glm5NextDecoderLayer::forward_local_moe(const at::Tensor& contribution, ForwardBatch& batch) {
  LocalMoe local;
  bool gathered = false;
  struct Scope {
    Glm5NextGatherHook& hook;
    ~Scope() { hook.replace = nullptr; }
  };
  at::Tensor input;
  {
    Scope scope{*gather_hook_};
    gather_hook_->replace = [&](const at::Tensor& rows, ForwardBatch& b, const Glm5NextGatherHook::Gather& gather) {
      if (gathered || (rows.size(0) && (rows.dim() != 2 || rows.size(1) != hidden_)))
        throw std::logic_error("GLM FFN boundary: expected one gather of the normalized rows");
      gathered = true;
      return gather_local_moe(rows, b, gather, local);
    };
    input = std::get<at::Tensor>(ffn_boundary_->prepare(contribution, batch));
  }
  if (!gathered) throw std::logic_error("GLM FFN boundary did not gather its rows");
  auto output = local.prequantized ? moe_->forward_prequantized(*local.prequantized, local.stage)
      : local.shared_on_gathered && tp_group_->rank() == 0 ? moe_->forward(input) : moe_->routed(input, gather_hook_->router);
  if (local.shared.defined()) {
    const auto current = c10::cuda::getCurrentCUDAStream(output.device().index());
    if (local.shared_done) {
      local.shared_done->block(current);
      c10::cuda::CUDACachingAllocator::recordStream(local.shared.storage().data_ptr(), current);
    }
#ifdef QVAC_GRID_NATIVE_MOE_CUDA
    // Adding into the owner's partial before the TP sum changes BF16
    // rounding when the same request is assigned to another rank.
    if (!moe_->prequantizes())
      return std::get<at::Tensor>(ffn_boundary_->finish(output, batch, local.shared));
#endif
    // Into this rank's slot of its partial sum; the return adds the ranks.
    output.narrow(0, local.first, local.shared.size(0)).add_(local.shared);
  }
  return std::get<at::Tensor>(ffn_boundary_->finish(output, batch));
}
at::Tensor Glm5NextDecoderLayer::forward(const at::Tensor& hidden, ForwardBatch& batch,
    layer_boundary::StageCall::Capture capture) {
  using namespace layer_boundary;
  if (!attn_boundary_) throw std::logic_error("GLM decoder used before stage construction");
  try {
    StageCall call; call.capture=std::move(capture);
    auto input=std::get<at::Tensor>(attn_boundary_->prepare(hidden,batch,std::move(call)));
    auto output=attention_(input);
    AttnTpContext::clear_attn_inputs();
    auto contribution=attn_boundary_->finish(output,batch);
    if (gather_hook_ && moe_ && moe_->local_shared())
      return forward_local_moe(std::get<at::Tensor>(contribution), batch);
    input=std::get<at::Tensor>(ffn_boundary_->prepare(contribution,batch));
    return std::get<at::Tensor>(ffn_boundary_->finish(feed_forward(input),batch));
  } catch (...) {
    residual_->clear_coefficients();
    AttnTpContext::clear_attn_inputs();
    residual_batch::clear(batch);
    throw;
  }
}
}  // namespace qvac_grid
