#include "qvac_grid/layers/hyperconnection/mhc_splits.h"
#include "qvac_grid/kernels/native_gdn.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/attention/kda_kernel_dispatcher.h"
#include "qvac_grid/kernels/native_moe.h"
#include "qvac_grid/kernels/native_sampling.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/layers/attention/linear_attn_backend.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/kernel_call.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include "qvac_grid/layers/linear/bf16_gemm.h"
#include "qvac_grid/layers/moe/moe_gate.h"
#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <ATen/ATen.h>
#include <iostream>
#include <utility>
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
namespace {
using namespace qvac_grid::native_moe;
void check_chain_penalties(const qvac_grid::PackageKernels& kernels) {
  using namespace qvac_grid;
  const auto device = at::Device(at::kCUDA, 0);
  ResolvedSamplingParameters active, neutral;
  active.frequency_penalty = 0.75f;
  active.presence_penalty = -0.5f;
  active.repetition_penalty = 1.3f;
  active.min_new_tokens = 4;
  BatchedPenalizerOrchestrator state(16, device);
  const std::int64_t stop[] = {7};
  const std::int64_t slots[] = {state.prepare(active, stop)};
  const std::int64_t previous[] = {3};
  state.cumulate_output_tokens(slots, previous);
  SamplingRow batch[] = {{&active, slots[0]}, {&neutral, -1}};
  SamplingBatchInfo info(batch, 16, device, &state, false);
  info.chain_prefix_lengths = {1, 0};
  auto candidates = at::tensor({3, 5, 3, 6, 1, 1, 1, 1}, at::kLong).view({2, 4});
  auto raw = at::randn({8, 16}, at::TensorOptions().device(device));
  auto actual = raw.clone();
  info.apply_chain_penalties(actual, candidates.to(device), kernels);
  // A second verification of the same prefix must see no rejected drafts.
  auto replay = raw.clone();
  info.apply_chain_penalties(replay, candidates.to(device), kernels);
  TORCH_CHECK(actual.equal(replay));
  for (int j = 0; j < 4; ++j) {
    const std::int64_t next[] = {candidates[0][j].item<std::int64_t>()};
    state.cumulate_output_tokens(slots, next);
    auto expected = raw.view({2, 4, 16}).select(1, j).contiguous();
    SamplingBatchInfo(batch, 16, device, &state, false).apply_logits_bias(expected, kernels);
    TORCH_CHECK(actual.view({2, 4, 16}).select(1, j).equal(expected), "chain position ", j);
  }
}
void check_generation_mhc(const qvac_grid::PackageKernels& kernels) {
  using namespace qvac_grid;
  constexpr int h = 4096;
  const auto rows = native_shapes::mhc(h)->switch_rows;
  const auto f = at::TensorOptions().device(at::kCUDA, 0).dtype(at::kFloat);
  const auto b = f.dtype(at::kBFloat16);
  auto x = at::randn({rows, h}, b), r = at::randn({rows, 4, h}, b);
  auto post = at::rand({rows, 4}, f), combine = at::rand({rows, 4, 4}, f);
  auto fn = at::randn({24, h * 4}, f) * 0.001;
  auto scale = at::ones({3}, f), base = at::randn({24}, f), norm = at::randn({h}, b);
  auto mhc = make_package_mhc_kernels(kernels);
  const auto run = [&](int n) {
    return mhc->fused(x.narrow(0, 0, n), r.narrow(0, 0, n), post.narrow(0, 0, n),
        combine.narrow(0, 0, n), fn, scale, base, norm, {4, h, 1.e-6, 1.e-6, 2., 20});
  };
  const auto check = [](const MhcBoundaryOutput& a, const MhcBoundaryOutput& b) {
    TORCH_CHECK(a.residual[0].equal(b.residual[0]) &&
        a.pre.layer_input[0].equal(b.pre.layer_input[0]) &&
        a.pre.post[0].equal(b.pre.post[0]) && a.pre.combine[0].equal(b.pre.combine[0]),
        "mHC changed the first token's residual or mixing coefficients");
  };
  const auto single = run(1), block = run(rows);
  AttentionBackend backend;
  ForwardContextScope context({backend});
  check(run(1), block);
  check(run(rows), block);
  ForwardFlagScope prefill(&ForwardContext::is_prefill, true);
  check(run(1), single);
}

void check_ordered_projections(const qvac_grid::PackageKernels& kernels) {
  qvac_grid::ModelWeights weights;
  const auto device = at::Device(at::kCUDA, 0);
  qvac_grid::MoEGate gate(weights, "router", 4096, 288, at::kBFloat16, device, kernels, true);
  gate.weight.normal_();
  auto keys = at::randn({128, 4096}, gate.weight.options());
  auto& context = at::globalContext();
  const auto backend = context.blasPreferredBackend();
  const auto reduction = context.allowBF16ReductionCuBLAS();
  context.setBlasPreferredBackend(at::BlasBackend::Cublaslt);
  context.setAllowBF16ReductionCuBLAS(false, false);
  for (int rows : {1, 2, 17, 128, 288, 319, 320, 321, 831, 832, 833}) {
    auto x = at::randn({rows, 4096}, gate.weight.options());
    auto projected = qvac_grid::ordered_bf16_input(x, keys.size(0));
    TORCH_CHECK(projected.size(0) == (rows == 1 ? 1 : std::max(rows, 832)));
    auto router_input = qvac_grid::ordered_bf16_input(x, gate.weight.size(0));
    TORCH_CHECK(router_input.size(0) == (rows == 1 ? 1 : std::max(rows, 320)));
    TORCH_CHECK(qvac_grid::ordered_bf16_input(x, 256).is_same(x));
    auto key = at::linear(projected, keys).narrow(0, 0, rows);
    TORCH_CHECK(key.view(at::kShort).equal(at::linear(x, keys).view(at::kShort)),
                "ordered key projection changed at rows=", rows);
    TORCH_CHECK(gate.forward(x).view(at::kInt).equal(at::mm(x, gate.weight.t(), at::kFloat).view(at::kInt)),
                "ordered router logits changed at rows=", rows);
  }
  // Check every padded shape, including one row. The wider attention
  // output projection uses a different cuBLASLt tactic from the router.
  const auto* plan = qvac_grid::native_shapes::ordered_bf16(16384, 4096);
  TORCH_CHECK(plan);
  auto weight = at::randn({4096, 16384}, gate.weight.options());
  auto values = at::randn({plan->min_rows + 1, weight.size(1)}, weight.options());
  for (int rows = 1; rows <= values.size(0); ++rows) {
    auto x = values.narrow(0, 0, rows);
    auto padded = qvac_grid::ordered_bf16_input(x, weight.size(0));
    TORCH_CHECK(padded.size(0) == std::max(rows, plan->min_rows));
    auto actual = at::linear(padded, weight).narrow(0, 0, rows);
    TORCH_CHECK(actual.view(at::kShort).equal(at::linear(x, weight).view(at::kShort)),
                "ordered attention output changed at rows=", rows);
  }
  context.setAllowBF16ReductionCuBLAS(true, true);
  auto decode = at::randn({8, 4096}, gate.weight.options());
  TORCH_CHECK(qvac_grid::ordered_bf16_input(decode, 288).is_same(decode));
  using Option = at::CuBLASReductionOption;
  context.setAllowBF16ReductionCuBLAS(reduction == Option::AllowReducedPrecisionWithSplitK,
                                    reduction != Option::DisallowReducedPrecisionDisallowSplitK);
  context.setBlasPreferredBackend(backend);
  std::cout << "ordered BF16 projections passed" << std::endl;
}

void check_linked_gdn_prefill() {
  using qvac_grid::native_cuda::supports_gdn_prefill;
  static_assert(!supports_gdn_prefill(0, 32));
  static_assert(!supports_gdn_prefill(8, 16));
  static_assert(!supports_gdn_prefill(32, 32));
  static_assert(!supports_gdn_prefill(12, 32));
  qvac_grid::GDNPrefillDomain domain;
  domain.device_major = 9;
  domain.key_dim = domain.value_dim = 128;
  domain.chunk_size = 4096;
  domain.state_dtype = qvac_grid::GDNPrefillDomain::StateDtype::Float32;
  domain.flashinfer_available = supports_gdn_prefill(16, 32);
  qvac_grid::LinearAttnBackendOptions options;
  TORCH_CHECK(flashinfer_gdn_prefill_default(options, domain) == "flashinfer");
  domain.native_max_prefill_chunk = domain.chunk_size - 1;
  TORCH_CHECK(flashinfer_gdn_prefill_default(options, domain).empty());
  domain.native_max_prefill_chunk = domain.chunk_size;
  TORCH_CHECK(flashinfer_gdn_prefill_default(options, domain) == "flashinfer");
  options.prefill = "triton";
  TORCH_CHECK(flashinfer_gdn_prefill_default(options, domain).empty());
}

void compare(const char* label, const Tensor& actual, const Tensor& ref, double tolerance = 0) {
  const auto error = (actual.to(at::kFloat) - ref.to(at::kFloat)).abs().max().item<float>();
  std::cout << label << " max_abs=" << error << std::endl;
  TORCH_CHECK(error <= tolerance, label, " error ", error);
}
}  // namespace

int main(int argc, char** argv) try {
  namespace shapes = qvac_grid::native_shapes;
  const bool glm = shapes::kda(128, 2) && shapes::mhc_prenorm(4096) && shapes::pool(4);
  const bool deepseek = shapes::projection(20480) && shapes::indexer(32, 128);
  if (argc == 2 && !glm) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: GLM projection profile required\n";
    return 0;
  }
  if (shapes::gdn(128, 16)) check_linked_gdn_prefill();
  using namespace qvac_grid::native_moe;
  at::manual_seed(7);
  const auto f = at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
  const auto b = f.dtype(at::kBFloat16);
  {
    auto logits = at::tensor({-2.f, 4.f, 0.f, 8.f}).to(f);
    apply_scaling_penalties(logits, at::tensor({0.5f, 2.f, 2.f, 1.f}).to(f));
    compare("repetition scaling", logits, at::tensor({-1.f, 2.f, 0.f, 8.f}).to(f));
    // Include the sign bit, a partial last word and two independent masks.
    auto mask = at::tensor({-2147483647, 0, 0, 1}, at::kInt).view({2, 2}).to(f.device());
    for (auto dtype : {at::kFloat, at::kHalf, at::kBFloat16}) {
      auto scores = at::ones({2, 33}, f.dtype(dtype));
      apply_token_mask(scores, mask);
      auto expected = at::full_like(scores, -INFINITY);
      expected[0][0].fill_(1);
      expected[0][31].fill_(1);
      expected[1][32].fill_(1);
      TORCH_CHECK(scores.equal(expected), "grammar mask mismatch");
    }
  }
  // This tie distinguishes residual-first rounding from contracting the
  // residual term into the rounded branch. Exercise both launch layouts.
  for (int n : {7, 129}) {
    auto x = at::full({n, 5120}, 1.5078125f, b);
    auto r = at::full({n, 4, 5120}, -1.078125f, b);
    auto p = at::full({n, 4}, 0.691612720489502f, f);
    auto c = at::zeros({n, 4, 4}, f);
    c.select(1, 0).fill_(0.9584522843360901f);
    auto out = at::empty_like(r);
    mhc_post(x, r, p, c, out);
    compare("mhc_post_rounding", out, at::full_like(out, 0.00946044921875f));
  }
  for (int h : {64, 128, 512, 1024, 4096, 5120, 7168}) {
    auto x = at::randn({17, h + 8}, b).narrow(1, 0, h);
    auto w = at::randn({h}, b);
    auto out = at::empty({17, h}, b);
    auto rms = [&](const Tensor& t) {
      return (t * at::rsqrt(t.square().mean(-1, true) + 1e-6) * w.to(at::kFloat)).to(at::kBFloat16);
    };
    norm(x, w, out, 1e-6);
    compare("rms", out, rms(x.to(at::kFloat)), 0.03125);
    auto res = at::randn({17, h}, b);
    auto sum = x.to(at::kFloat) + res.to(at::kFloat);
    auto hidden = x.contiguous();
    norm(hidden, w, hidden, 1e-6, res);
    compare("fused", hidden, rms(sum), 0.03125);
    compare("residual", res, sum.to(at::kBFloat16));
    auto bias = at::randn({h}, f);
    auto gain = at::randn({h}, f);
    norm(x, gain, out, 1e-6, {}, bias);
    compare("layer", out, at::layer_norm(x.to(at::kFloat), {h}, gain, bias, 1e-6).to(at::kBFloat16), 0.03125);
  }
  for (int group : {64, 128})
    for (bool round : {false, true}) {
      auto x = at::randn({37, group}, b);
      x[0].zero_();
      auto q = at::empty_like(x, b.dtype(at::kFloat8_e4m3fn));
      auto s = at::empty({37, 1}, f);
      quantize(x, q, s, group, round);
      auto expected = at::amax(x.to(at::kFloat).abs(), {1}, true).clamp_min(1.e-4) * (1.f / 448.f);
      // LibTorch's CUDA exp2 reference can invoke NVRTC. Use the CPU for
      // this small reference vector so even the test needs no JIT.
      if (round) expected = at::exp2(at::ceil(at::log2(expected.cpu()))).to(x.device());
      compare("scales", s, expected, 1.e-8);
      compare("e4m3", q, (x.to(at::kFloat) / expected).clamp(-448, 448).to(at::kFloat8_e4m3fn));
    }
  for (int top : {8, 6}) for (int h : {512, 4096, 5120}) {
    auto ids = at::randint(-3, 3 * top, {3, top}, f.dtype(at::kInt));
    ids[0].fill_(-1);
    auto data = at::randn({3 * top, h}, b);
    auto out = at::empty({3, h}, b);
    auto weights = at::rand({3, top}, f);
    auto masked = weights.masked_fill(ids < 0, 0.f).unsqueeze(-1);
    auto gathered = data.index_select(0, ids.flatten().clamp_min(0)).view({3, top, h});
    auto ref = (gathered.to(at::kFloat) * masked).sum(1);
    reduce_experts(data, ids, weights, out, 2.5f, true);
    compare("packed", out, (ref * 2.5f).to(at::kBFloat16), 0.03125);
    auto shared = at::randn_like(out);
    reduce_experts(data, ids, weights, out, 1.f, true, shared);
    compare("shared", out, ref.to(at::kBFloat16) + shared, 0.03125);
    auto routed = at::empty_like(out);
    reduce_experts(data, ids, weights, routed, 1.f, true);
    compare("shared_bf16_boundary", out, routed + shared);
    reduce_experts(gathered, ids, weights, out, 2.5f, false);
    compare("indexed", out, (gathered.to(at::kFloat) * (masked * 2.5f)).sum(1).to(at::kBFloat16), 0.03125);
  }
  for (int h : {4096, 5120}) {
    if (!qvac_grid::native_shapes::mhc(h)) continue;
    const int n = h == 5120 ? 129 : 7, splits = 4;
    auto x = at::randn({n, h}, b), r = at::randn({n, 4, h}, b);
    auto p = at::rand({n, 4}, f), c = at::rand({n, 4, 4}, f);
    auto cur = at::empty_like(r);
    mhc_post(x, r, p, c, cur);
    auto ref = p.unsqueeze(2) * x.to(at::kFloat).unsqueeze(1);
    for (int j = 0; j < 4; ++j)
      ref = at::addcmul(ref, c.select(1, j).unsqueeze(-1), r.select(1, j).to(at::kFloat).unsqueeze(1));
    compare("mhc_post", cur, ref.to(at::kBFloat16), 0.03125);
    auto fn = at::randn({24, h * 4}, f) * 0.001;
    auto dot = at::empty({splits, n, 24}, f), sq = at::empty({splits, n}, f);
    mhc_dot(cur, fn, dot, sq);
    auto flat = cur.flatten(1).to(at::kFloat);
    compare("mhc_dot", dot.sum(0), at::mm(flat, fn.t()), 0.0001);
    compare("mhc_square", sq.sum(0) / (4 * h), flat.square().mean(1), 0.00001);
    if (h == 4096) {
      // The four residual streams share each hidden-axis slice. Splitting
      // their flattened storage instead gives a different FP32 reduction.
      for (int parts : {4, 8}) {
        auto updated = at::empty_like(r), projection = at::empty({parts, n, 24}, f);
        auto square = at::empty({parts, n}, f);
        mhc_post_project(x, r, p, c, fn, updated, projection, square);
        TORCH_CHECK(updated.equal(cur), "fused mHC residual rounding");
        auto slices = cur.to(at::kFloat).view({n, 4, parts, h / parts}).permute({2, 0, 1, 3}).flatten(2);
        auto weights = fn.view({24, 4, parts, h / parts}).permute({2, 0, 1, 3}).flatten(2);
        compare("fused mHC projection", projection, at::bmm(slices, weights.transpose(1, 2)), 0.0001);
        compare("fused mHC square", square / (4 * h / parts), slices.square().mean(2), 0.00001);
      }
    }
    auto scale = at::rand({3}, f), base = at::randn({24}, f);
    auto w = at::randn({h}, b);
    auto layer = at::empty_like(x), pre = at::empty_like(p);
    auto v = dot.sum(0) * at::rsqrt(sq.sum(0).unsqueeze(1) / (4 * h) + 1.e-6);
    auto pre_ref = at::sigmoid(v.narrow(1, 0, 4) * scale[0] + base.narrow(0, 0, 4)) + 1.e-6;
    auto post_ref = at::sigmoid(v.narrow(1, 4, 4) * scale[1] + base.narrow(0, 4, 4)) * 2;
    auto matrix =
        at::softmax((v.narrow(1, 8, 16) * scale[2] + base.narrow(0, 8, 16)).view({n, 4, 4}), 2) + 1.e-6;
    for (int k = 0; k < 20; ++k) {
      if (k) matrix /= matrix.sum(2, true) + 1.e-6;
      matrix /= matrix.sum(1, true) + 1.e-6;
    }
    mhc_mix(v, {}, {}, scale, base, {}, pre, p, c, 0.f, 1.e-6, 2.f, 20);
    compare("sinkhorn_pre", pre, pre_ref, 1.e-6);
    compare("sinkhorn_post", p, post_ref, 1.e-6);
    compare("sinkhorn_mix", c, matrix, 1.e-6);
    mhc_stats(dot, sq, scale, base, pre, p, c, h, 1.e-6, 1.e-6, 20);
    compare("mhc_stats_pre", pre, pre_ref, 1.e-6);
    compare("mhc_stats_post", p, post_ref, 1.e-6);
    compare("mhc_stats_mix", c, matrix, 1.e-6);
    mhc_stats(dot, sq, scale, base, pre, p, c, h, 1.e-6, 1.e-6, 20, true);
    compare("split_stats_pre", pre, pre_ref, 1.e-6);
    compare("split_stats_post", p, post_ref, 1.e-6);
    compare("split_stats_mix", c, matrix, 1.e-6);
    mhc_mix(dot, sq, cur, scale, base, w, layer, p, c, 1.e-6, 1.e-6, 2.f, 20);
    compare("mhc_post_gate", p, post_ref, 1.e-6);
    compare("mhc_matrix", c, matrix, 1.e-6);
    auto mixed = (pre_ref.unsqueeze(2) * cur.to(at::kFloat)).sum(1);
    auto inv = at::rsqrt(mixed.square().mean(1, true) + 1.e-6);
    compare("mhc_input", layer,
            (mixed.to(at::kBFloat16).to(at::kFloat) * inv * w.to(at::kFloat)).to(at::kBFloat16), 0.03125);
  }
  for (int n : {1, 7, 32, 63, 64}) {
    for (int block : {4, 16, 64}) {
      auto ids = at::randint(-1, 5, {n}, f.dtype(at::kInt));
      ids[0].fill_(-1);
      auto sorted = at::empty({n * block}, ids.options());
      auto experts = at::empty_like(ids), count = at::empty({2}, ids.options());
      align_small(ids, sorted, experts, count, block);
      auto host = ids.cpu();
      std::vector<int> order, blocks;
      int inactive = 0;
      for (int expert = -1; expert < 5; ++expert) {
        for (int i = 0; i < n; ++i)
          if (host.data_ptr<int>()[i] == expert) order.push_back(i);
        while (order.size() % block) order.push_back(n);
        blocks.resize(order.size() / block, expert);
        if (expert == -1) inactive = blocks.size();
      }
      TORCH_CHECK(count[0].item<int>() == int(order.size()) && count[1].item<int>() == inactive);
      TORCH_CHECK(at::equal(sorted.narrow(0, 0, order.size()).cpu(), at::tensor(order)));
      TORCH_CHECK(at::equal(experts.narrow(0, 0, blocks.size()).cpu(), at::tensor(blocks)));
    }
  }
  auto map = at::tensor({1, -1, 0, 2, -1, 3}, f.dtype(at::kInt));
  auto x = at::randn({3, 5120}, b);
  auto packed = at::empty({4, 5120}, b);
  permute(x, packed, map, 2);
  compare("permute", packed, at::stack({x[1], x[0], x[1], x[2]}));
  auto gate = (at::randn({37, 4616}, b) * 12).narrow(1, 0, 4608);
  auto down = at::empty({37, 2304}, b);
  activate(gate, down, 10.f);
  auto silu = at::silu(gate.narrow(1, 0, 2304).to(at::kFloat).clamp_max(10)).to(at::kBFloat16);
  compare("silu", down, silu * gate.narrow(1, 2304, 2304).clamp(-10, 10), 0.015625);
  for (int valid : {0, 7, 37}) {
    auto padded = at::full_like(down, -777);
    auto count = at::full({1}, valid, f.dtype(at::kInt));
    activate(gate, padded, 10.f, count);
    TORCH_CHECK(at::equal(padded.narrow(0, 0, valid), down.narrow(0, 0, valid)));
    TORCH_CHECK(padded.narrow(0, valid, 37 - valid).eq(-777).all().item<bool>());
  }
  auto counts = at::zeros({8}, f.dtype(at::kLong));
  const int64_t host_counts[] = {0, 3, 7, 9, 13, 16, 19, 33};
  token_counts(counts, host_counts, 8);
  TORCH_CHECK(at::equal(counts.cpu(), at::from_blob(const_cast<int64_t*>(host_counts), {8}, at::kLong)));
  auto rows = at::randn({8, 5120}, b);
  auto global = at::zeros({16, 5120}, b);
  copy_rows(global, rows, counts[1], counts[2], false);
  auto local = at::full_like(rows, -777);
  copy_rows(local, global, counts[1], counts[2], true);
  rows[7].zero_();
  compare("dp_copy", local, rows);
  copy_rows(local, global, counts[5], counts[0], true);
  TORCH_CHECK(local.eq(0).all().item<bool>());
  local.fill_(1);
  copy_rows(local, global, counts[4], counts[2], true);
  TORCH_CHECK(at::equal(local.narrow(0, 0, 3), global.narrow(0, 13, 3)));
  TORCH_CHECK(local.narrow(0, 3, 5).eq(0).all().item<bool>());
  auto loc = at::tensor({0, 5, 4, 3, 2, 1, 7, 6}, f.dtype(at::kInt));
  auto kv = at::zeros_like(rows, b.dtype(at::kFloat8_e4m3fn));
  cache_latent(kv, rows, loc, 5120);
  auto expected = rows.index_select(0, loc);
  expected[0].zero_();
  compare("latent", kv, expected.to(at::kFloat8_e4m3fn));
  auto kc = at::zeros_like(kv), vc = at::zeros_like(kv);
  auto committed = at::tensor({2, 3}, loc.options());
  cache_prefix(rows, rows, kc, vc, loc.view({2, 4}), committed, 5120, 2.f, 4.f, true, false);
  auto valid = at::tensor({0, 1, 4, 5, 6}, loc.options());
  expected.zero_();
  expected.index_copy_(0, loc.index_select(0, valid).to(at::kLong), rows.index_select(0, valid));
  compare("prefix_k", kc, (expected / 2).to(at::kFloat8_e4m3fn));
  compare("prefix_v", vc, (expected / 4).to(at::kFloat8_e4m3fn));
  {
    auto i32 = f.dtype(at::kInt), i64 = f.dtype(at::kLong);
    auto table = at::arange(32, i32).view({2, 16});
    auto bonus = at::tensor({10, 11}, i64), prefix = at::tensor({3, 15}, i64),
         requests = at::tensor({1, 0}, i64);
    auto ids = at::empty({2, 4}, i64), pos = at::empty_like(ids), slots = at::empty_like(ids);
    draft_prepare(bonus, prefix, requests, table, ids, pos, slots, 99);
    compare("draft_ids", ids.flatten(), at::tensor({10, 99, 99, 99, 11, 99, 99, 99}, i64));
    compare("draft_pos", pos.flatten(), at::tensor({3, 4, 5, 6, 15, 16, 17, 18}, i64));
    compare("draft_slots", slots.flatten(), at::tensor({19, 20, 21, 22, 15, 0, 0, 0}, i64));
    auto x = at::tensor({1, 2, 3, 4, 5, 6, 7, 8}, i64).view({2, 4});
    auto y = at::tensor({2, 3, 4, 9, 6, 1, 8, 2}, i64).view({2, 4});
    auto accepted = at::empty({2}, i32), commit = at::empty_like(accepted), next = at::empty_like(prefix);
    draft_accept(x, y, accepted, commit, bonus, ids, prefix, next);
    compare("draft_accepted", accepted, at::tensor({3, 1}, i32));
    compare("draft_commit", commit, at::tensor({4, 2}, i32));
    compare("draft_next", next, at::tensor({7, 17}, i64));
    compare("draft_tokens", ids.flatten(), at::tensor({2, 3, 4, 9, 6, 1, 8, 0}, i64));
    auto hidden = at::randn({8, 512}, b), delta = at::randn({8, 2, 32}, b), base = at::randn({2, 512}, b);
    auto out = at::empty_like(hidden);
    draft_conv(hidden, delta, base, out, 4, 16, 2);
    auto prev = at::roll(hidden, {1}, {0});
    prev[0].zero_();
    prev[4].zero_();
    auto coef = delta.to(at::kFloat).repeat_interleave(16, 2) + base.to(at::kFloat);
    compare("draft_conv", out, (coef.select(1, 0) * hidden + coef.select(1, 1) * prev).to(at::kBFloat16));
    auto scores = at::zeros({2, 7, 16, 16}, f);
    auto candidates = at::arange(2 * 7 * 16, i64).view({2, 7, 16});
    auto uniforms = at::full({2, 7}, 0.55, f), temp = at::ones({2}, f);
    auto greedy = at::tensor({1, 0}, i32).to(at::kBool);
    auto chosen = at::empty({2, 7}, i64), prob = at::empty({2, 7, 16}, f);
    scores[0][0][0][2].fill_(3);
    scores[0][1][2][4].fill_(3);
    draft_walk(scores, candidates, uniforms, temp, greedy, chosen, prob);
    compare("draft_greedy", chosen[0], at::tensor({2, 20, 32, 48, 64, 80, 96}, i64));
    compare("draft_sample", chosen[1], candidates[1].select(1, 8));
    compare("draft_prob", prob.sum(-1), at::ones({2, 7}, f));
  }
  if (glm) {
    auto i32 = f.dtype(at::kInt), i64 = f.dtype(at::kLong);
    auto pages = at::tensor({4, 5, 6, 7, 8, 9, 10, 11}, i32).view({2, 4});
    auto offsets = at::tensor({0, 1}, i32), sizes = at::ones({2}, i32);
    auto starts = at::tensor({0, 2}, i32), lengths = at::tensor({2, 1}, i32);
    auto pooled = at::tensor({3, 4, 68}, i32), concat = at::empty_like(offsets);
    auto ks = at::empty_like(pooled), ke = at::empty_like(pooled);
    pool_layout(pages, offsets, sizes, starts, lengths, pooled, concat, ks, ke, 4);
    compare("pool_pages", concat, at::tensor({1, 2}, i32));
    compare("pool_start", ks, at::tensor({0, 0, 64}, i32));
    compare("pool_end", ke, at::tensor({3, 4, 128}, i32));
    auto tk = at::zeros({2, 12, 128}, b), ts = at::zeros_like(tk);
    auto k = at::randn({8, 128}, b), s = at::randn_like(k), ape = at::randn({4, 128}, f);
    auto buf = at::zeros({3, 64 * 132}, f.dtype(at::kByte)), dest = at::tensor({64, 65}, i64);
    auto req = at::ones({2}, i64);
    pool_scatter(tk, ts, k, s, req, at::tensor({0, 4}, i32), at::tensor({0, 4}, i64), lengths, 4);
    compare("pool_scatter", tk[1].narrow(0, 0, 2), k.narrow(0, 0, 2));
    pool_extend(tk, ts, k, s, req, lengths, at::tensor({2, 5}, i64), at::tensor({0, 4}, i32), ape, buf, dest,
                true);
    auto keys = at::empty({2, 128}, buf.options()), scales = at::empty({2}, f);
    pool_gather(buf, at::ones({1}, i32), keys, scales, 4);
    auto vals = (at::softmax(s.view({2, 4, 128}).to(at::kFloat) + ape, 1) * k.view({2, 4, 128})).sum(1);
    auto rot = vals.to(at::kBFloat16).to(at::kFloat);
    for (int d = 1; d < 128; d *= 2) {
      auto halves = rot.view({-1, 2, d});
      auto a = halves.select(1, 0), z = halves.select(1, 1);
      rot = at::stack({a + z, a - z}, 1).reshape({2, 128});
    }
    rot = (rot / std::sqrt(128.f)).to(at::kBFloat16).to(at::kFloat);
    compare("pool_fp8", keys.view(at::kFloat8_e4m3fn), (rot / scales.unsqueeze(1)).to(at::kFloat8_e4m3fn));
    auto ws = at::empty({1}, i32), first = at::empty_like(ws), requests = at::empty({1}, i64);
    auto loc = at::empty({1, 2}, i64), seq = at::empty({8}, i32), pl = at::empty_like(seq);
    pool_plan(at::zeros_like(ws), at::ones_like(requests), pages.repeat_interleave(4, 0), requests, ws, first,
              loc, seq, pl, 8, 4);
    compare("pool_dest", loc.flatten(), dest);
    compare("pool_lengths", pl, at::tensor({0, 0, 0, 1, 1, 1, 1, 2}, i32));
    auto spec = at::zeros_like(buf);
    pool_commit(tk, ts, k, s, requests, ws, first, loc, at::ones({8}, i64), {}, ape, spec, 8, true);
    compare("pool_commit", spec, buf);
    auto decoded = at::zeros_like(buf);
    auto tail_k = at::zeros({2, 4, 128}, b), tail_s = at::zeros_like(tail_k);
    for (int i = 0; i < 8; ++i) {
      pool_decode(tail_k, tail_s, k.slice(0, i, i+1), s.slice(0, i, i+1), requests,
                  at::full_like(requests, i), at::full_like(ws, i+1), at::ones_like(requests),
                  pages.slice(0, 0, 1), ape, decoded, true);
    }
    compare("pool_decode", decoded, buf);
    compare("pool_decode_tail", tail_k[1], k.slice(0, 4));
  }
  {
    auto i32 = f.dtype(at::kInt), i64 = f.dtype(at::kLong);
    auto conv = at::randn({3, 5, 33}, b), ssm = at::randn({3, 5, 65536}, f);
    auto conv_expected = conv.clone(), temporal = ssm.clone();
    track_mamba(conv, ssm, at::tensor({1, 2, -1}, i32), at::tensor({1, 0, 1}, i32).to(at::kBool),
                at::tensor({3, 4, 2}, i64), 3);
    conv_expected.select(1, 3).copy_(conv_expected.select(1, 1));
    temporal.select(1, 3).copy_(temporal.select(1, 1));
    TORCH_CHECK(conv.equal(conv_expected) && ssm.equal(temporal));
    auto seq = at::tensor({5, 128}, i32), req = at::tensor({1, 0}, i64);
    auto full = at::empty_like(seq), cu = at::empty({3}, i32);
    auto table = at::arange(512, i32).view({2, 256});
    auto pages = at::zeros({16, 256}, i32), real = at::zeros({16, 4}, i32);
    auto expanded = at::empty({16}, i32), dsa = at::empty_like(expanded), sum = at::empty({17}, i32);
    dsa_pooled_metadata(seq, req, table, full, cu, pages, expanded, dsa, sum, real, 2, 8, 4, 64, 2, true);
    compare("verify_cu", cu, at::tensor({0, 13, 149}, i32));
    compare("verify_real", real[8], at::arange(4, i32));
    compare("verify_tail", dsa.slice(0, 8), at::tensor({65, 66, 67, 64, 65, 66, 67, 64}, i32));
    compare("verify_indptr", sum.slice(0, 1), dsa.cumsum(0));
    seq = at::tensor({0, 131}, i32);
    dsa_pooled_metadata(seq, req, table, full, cu, pages, expanded, dsa, sum, real, 2, 1, 4, 64, 2, false);
    compare("decode_lengths", expanded.slice(0, 0, 2), seq);
    compare("decode_cu", cu, at::tensor({0, 0, 131}, i32));
    compare("decode_tail", dsa.slice(0, 0, 2), at::tensor({0, 67}, i32));
    compare("decode_indptr", sum.slice(0, 0, 3), at::tensor({0, 0, 67}, i32));
    compare("decode_real", real[1], at::arange(4, i32));
    auto lens = at::tensor({6, 7, 3, 4}, i32);
    auto requests = at::tensor({1, 1, 0, 0}, i64), valid = at::tensor({0, 3}, i64);
    auto map = at::arange(512, i64) + 100, loc = at::tensor({4, 6, 8, 10}, i64);
    auto indices = at::zeros({4, 6}, i32), lengths = at::zeros_like(lens);
    dspark_window(lens, requests, valid, table, map, loc, indices, lengths, 2, 4);
    compare("dspark_window", indices[0], at::tensor({359, 360, 104, 106, -1, -1}, i32));
    compare("dspark_lengths", lengths, at::full({4}, 4, i32));
    auto r = at::randn({8, 4, 5120}, b), pre = at::rand({8, 4}, f);
    auto layer = at::empty({8, 5120}, b);
    hc_combine(r, pre, layer);
    compare("ds_combine", layer, (r * pre.unsqueeze(2)).sum(1).to(at::kBFloat16), 0.015625);
    auto fused = at::empty_like(layer);
    auto gamma = at::ones({5120}, b);
    hc_combine(r, pre, fused, gamma, 1.e-6);
    norm(layer, gamma, layer, 1.e-6);
    compare("ds_combine_norm", fused, layer);
    auto kv = at::randn({8, 3, 512}, b), gain = at::randn({3, 128}, b);
    auto eps = at::full({3}, 1.e-6, f), pos = at::arange(8, i64);
    auto kvout = at::empty({3, 16, 2, 128}, b).narrow(1, 0, 8), vo = at::empty_like(kvout);
    auto angle = at::randn({8, 64}, f);
    auto lut = at::cat({angle.cos(), angle.sin()}, 1);
    stacked_rope(kv, gain, eps, lut, pos, kvout, vo, 128);
    auto key = kv.narrow(2, 0, 256).reshape({8, 3, 2, 128}).transpose(0, 1).to(at::kFloat);
    key = key * at::rsqrt(key.square().mean(-1, true) + 1.e-6) * gain.view({3, 1, 1, 128});
    auto a = key.narrow(3, 0, 64), z = key.narrow(3, 64, 64);
    auto c = angle.cos().view({1, 8, 1, 64}), s = angle.sin().view({1, 8, 1, 64});
    compare("stacked_rope", kvout, at::cat({a * c - z * s, z * c + a * s}, 3).to(at::kBFloat16), 0.03125);
    compare("stacked_v", vo, kv.narrow(2, 256, 256).reshape({8, 3, 2, 128}).transpose(0, 1));
    auto qkv = at::randn({8, 4 * 128}, b);
    auto before = qkv.clone();
    table_rope(qkv, gain[0], gain[1], lut, pos, {}, 2, 1, 128, 1.e-6, true);
    compare("qk_v", qkv.narrow(1, 384, 128), before.narrow(1, 384, 128));
    for (int h = 0; h < 3; ++h) {
      auto q = before.narrow(1, 128 * h, 128).to(at::kFloat);
      q = (q * at::rsqrt(q.square().mean(-1, true) + 1.e-6) * gain[h == 2 ? 1 : 0])
              .to(at::kBFloat16)
              .to(at::kFloat);
      auto x1 = q.narrow(1, 0, 64), x2 = q.narrow(1, 64, 64);
      auto y = at::cat({x1 * angle.cos() - x2 * angle.sin(), x2 * angle.cos() + x1 * angle.sin()}, 1);
      compare("qk_rope", qkv.narrow(1, 128 * h, 128), y.to(at::kBFloat16), 0.03125);
    }
  }
  {
    // A cancellation tie in each component distinguishes which product
    // was rounded before the FMA. Check padding and both index dtypes.
    auto table = at::tensor({1.f, 0.f, 1.f, 0.f, 0.9613900780677795f, -0.2751893103122711f,
                             -0.9069072604179382f, 0.4213303327560425f}, f).view({2, 4});
    auto pairs = at::tensor({0.5859375f, -2.046875f, 0.5234375f, 0.2431640625f}, f).to(at::kBFloat16);
    for (auto type : {at::kInt, at::kLong}) {
      auto q = at::ones({2, 5, 12}, b);
      auto tail = q.slice(2, 8);
      tail.copy_(pairs);
      query_rope_tail(tail, table, at::tensor({1, 0}, f.dtype(type)));
      TORCH_CHECK(q.slice(2, 0, 8).eq(1).all().item<bool>() && tail[1].equal(pairs.expand({5, 4})) &&
                  tail[0].select(1, 0).eq(3.647804260253906e-05).all().item<bool>() &&
                  tail[0].select(1, 3).eq(1.2814998626708984e-05).all().item<bool>(),
                  "in-place query RoPE rounding or stride mismatch");
    }
  }
  if (glm) {
    const int n = 8, h = 2, d = 128;
    auto i32 = f.dtype(at::kInt), i64 = f.dtype(at::kLong);
    auto seq = at::tensor({0, n}, i32), slots = at::ones({1}, i32), rows = at::zeros({1}, i32);
    auto q = at::randn({1, n, h, d}, b), k = at::randn_like(q), v = at::randn_like(q);
    auto a = at::randn({n, h * d}, b), beta = at::randn({n, h}, b);
    auto al = at::rand({h}, f), dt = at::randn({h, d}, f);
    auto state = at::randn({3, h, d, d}, f) * 0.1;
    auto saved = state.clone(), out = at::empty_like(v);
    auto rv = at::empty({1, h, 16, d}, b), rk = at::empty_like(rv);
    auto gate = at::empty({1, h, 16, d}, f), rates = at::empty({1, h, 16}, f);
    kda(q, k, v, a, beta, al, dt, state, slots, seq, out, true, -5.f, rows, {}, rv, rk, gate, rates, {}, {});
    compare("kda_verify_state", state, saved);
    // Compare the vector loads against the same recurrence on an offset view.
    auto offset = at::empty({state.numel() + 1}, f).slice(0, 1).view_as(state);
    offset.copy_(saved);
    auto scalar = at::empty_like(out);
    kda(q, k, v, a, beta, al, dt, offset, slots, seq, scalar, true, -5.f, rows, {},
        at::empty_like(rv), at::empty_like(rk), at::empty_like(gate), at::empty_like(rates), {}, {});
    TORCH_CHECK(at::equal(out, scalar) && at::equal(offset, saved), "unaligned KDA verification mismatch");
    // Two short sequences use the scalar replay path individually. Pack
    // them with empty rows and reversed ring IDs to exercise the fast path.
    {
      auto verify = [&](bool packed) {
        auto result = at::zeros_like(out);
        auto vals = at::zeros({2, h, 16, d}, b), keys = at::zeros_like(vals);
        auto gates = at::zeros({2, h, 16, d}, f), rates = at::zeros({2, h, 16}, f);
        auto run = [&](int start, int count, at::Tensor ids, at::Tensor offsets, at::Tensor rings) {
          kda(q.narrow(1, start, count), k.narrow(1, start, count), v.narrow(1, start, count),
              a.narrow(0, start, count), beta.narrow(0, start, count), al, dt, state, ids, offsets,
              result.narrow(1, start, count), true, -5.f, rings, {}, vals, keys, gates, rates, {}, {});
        };
        if (packed) {
          run(0, n, at::tensor({1, -1, 2, -1}, i64), at::tensor({0, 3, 3, n, n}, i32),
              at::tensor({1, -1, 0, -1}, i64));
        } else {
          run(0, 3, slots, at::tensor({0, 3}, i32), at::ones({1}, i32));
          run(3, n - 3, at::tensor({2}, i32), at::tensor({0, n - 3}, i32), rows);
        }
        TORCH_CHECK(at::equal(state, saved), "verification committed state before acceptance");
        return std::vector<at::Tensor>{result, vals, keys, gates, rates};
      };
      auto individual = verify(false), packed = verify(true);
      for (size_t i = 0; i < packed.size(); ++i)
        TORCH_CHECK(at::equal(individual[i], packed[i]), "ragged KDA verification mismatch at ", i);
    }
    auto ref = state[1].clone(), tracked = ref.clone();
    for (int t = 0; t < n; ++t) {
      auto g = -5.f * at::sigmoid(at::exp(al).view({h, 1}) * (a[t].view({h, d}) + dt));
      auto kt = k[0][t].to(at::kFloat), qt = q[0][t].to(at::kFloat);
      kt *= at::rsqrt(kt.square().sum(-1, true) + 1.e-6);
      qt *= at::rsqrt(qt.square().sum(-1, true) + 1.e-6) / std::sqrt(128.f);
      ref *= at::exp(g).unsqueeze(1);
      auto update = (v[0][t].to(at::kFloat) - (ref * kt.unsqueeze(1)).sum(-1)) *
                    at::sigmoid(beta[t].to(at::kFloat)).unsqueeze(1);
      ref += update.unsqueeze(2) * kt.unsqueeze(1);
      if (t == 2) tracked = ref.clone();
      compare("kda_output", out[0][t], (ref * qt.unsqueeze(1)).sum(-1).to(at::kBFloat16), 0.0005);
    }
    kda_fold(state.unsqueeze(0), rv.unsqueeze(0), rk.unsqueeze(0), gate.unsqueeze(0), rates.unsqueeze(0),
             slots, at::tensor({n}, i32), at::tensor({2}, i64), at::tensor({2}, i64));
    compare("kda_committed", state[1], ref, 1.e-5);
    compare("kda_tracked", state[2], tracked, 1.e-5);
    {
      auto prefill = at::empty_like(out), work = saved.clone();
      kda(q, k, v, a, beta, al, dt, work, slots, seq, prefill, true, -5.f, {}, {}, {}, {}, {}, {}, {}, {});
      compare("kda_prefill_state", work[1], ref, 1.e-5);
      compare("kda_prefill_output", prefill, out);
      TORCH_CHECK(at::equal(work[1], state[1]), "committed KDA state differs from full replay");
      for (int accepted = 1; accepted < n; ++accepted) {
        auto folded = saved.clone(), direct = saved.clone();
        kda_fold(folded.unsqueeze(0), rv.unsqueeze(0), rk.unsqueeze(0), gate.unsqueeze(0),
                 rates.unsqueeze(0), slots, at::tensor({accepted}, i32), {}, {});
        kda(q.narrow(1, 0, accepted), k.narrow(1, 0, accepted), v.narrow(1, 0, accepted),
            a.narrow(0, 0, accepted), beta.narrow(0, 0, accepted), al, dt, direct, slots,
            at::tensor({0, accepted}, i32), prefill.narrow(1, 0, accepted), true, -5.f,
            {}, {}, {}, {}, {}, {}, {}, {});
        TORCH_CHECK(at::equal(folded, direct), "KDA state mismatch at accepted length ", accepted);
        TORCH_CHECK(at::equal(prefill.narrow(1, 0, accepted), out.narrow(1, 0, accepted)),
                    "KDA verification mismatch at accepted length ", accepted);
      }
    }
    auto conv = at::randn({3, 128, 3}, b), old = conv.clone();
    auto input = at::randn({8, 128}, b), w = at::randn({128, 4}, b), result = at::empty_like(input);
    auto windows = at::empty({1, 8, 128, 3}, b);
    kda_conv(input, w, conv, slots, windows, rows, result, 8);
    auto sequence = at::cat({old[1].t(), input}, 0).to(at::kFloat);
    auto cs = (sequence.unfold(0, 4, 1) * w).sum(-1);
    compare("conv", result, at::silu(cs).to(at::kBFloat16), 0.015625);
    conv_scatter(windows.unsqueeze(0), conv.unsqueeze(0), slots, at::tensor({5}, i64), at::tensor({2}, i64),
                 at::tensor({2}, i64), 1, 1);
    compare("conv_committed", conv[1], sequence.narrow(0, 6, 3).t());
    compare("conv_tracked", conv[2], sequence.narrow(0, 3, 3).t());
    auto gain = at::randn({128}, b);
    auto y = result.to(at::kFloat);
    gated_norm(result, input, gain, 1.e-6, false);
    compare("gated_norm", result,
            (y * at::rsqrt(y.square().mean(1, true) + 1.e-6) * gain * at::silu(input.to(at::kFloat)))
                .to(at::kBFloat16),
            0.03125);
  }
  {
    auto i32 = f.dtype(at::kInt), i64 = f.dtype(at::kLong);
    auto x = at::randn({8, 128}, b), w = at::randn({128, 4}, f);
    auto hist = at::randn({2, 128, 3}, b), old = hist[1].clone(), out = at::empty_like(x);
    auto slots = at::ones({1}, i32), starts = at::tensor({0, 8}, i32);
    kda_prompt(x.t(), w, hist, slots, slots.to(at::kBool), starts, {}, out.t(), 8);
    auto seq = at::cat({old.t(), x}, 0).to(at::kFloat);
    compare("prompt_conv", out, at::silu((seq.unfold(0, 4, 1) * w).sum(-1)).to(at::kBFloat16), 0.015625);
    compare("prompt_history", hist[1], x.narrow(0, 5, 3).t());
    auto logits = at::randn({3, 2048}, b), bias = at::randn_like(logits), store = at::empty({3, 2048}, f);
    auto partial = at::empty({3, 2, 2}, f), result = at::empty({3}, i64);
    logits[0][0] = 42;
    logits[1][2000] = 100;
    markov(logits, bias, store, at::zeros({3}, f), at::zeros({1}, i64), partial, 42, 0, 0, 2000, 0, true,
           true);
    markov_finish(partial.view({3, 4}), result);
    auto ref = logits.to(at::kFloat) + bias.to(at::kFloat);
    compare("markov_logits", store.narrow(1, 0, 2000), ref.narrow(1, 0, 2000));
    compare("markov_argmax", result, ref.narrow(1, 0, 2000).argmax(1));
    auto cand = at::tensor({1, 2, 3, 4, 5, 6}, i64).view({2, 3});
    auto y = at::tensor({2, 7, 9, 5, 6, 8}, i64);
    auto count = at::empty({2}, i32), bonus = at::empty({2}, i64), tokens = at::empty_like(cand);
    dspark_verify(cand, y, count, bonus, {});
    dspark_verify(cand, {}, count, bonus, tokens);
    compare("dspark_verified", tokens, at::tensor({2, 7, 0, 5, 6, 8}, i64).view({2, 3}));
    auto ids = at::tensor({1, 3, 7}, i64), pos = at::arange(3, i32);
    auto history = at::zeros({2, 3}, i32), saved = at::empty({3, 4}, i32);
    auto hashes = at::empty({3, 1, 3}, i64), loc = at::ones_like(ids), begin = at::zeros({1}, i32);
    engram_hash(ids, pos, slots, begin, loc, history, at::arange(8, i64), at::ones({1, 4}, i64),
                at::full({1, 3, 1}, 97, i64), at::zeros({1, 3}, i64), hashes, saved, 3, 0, false);
    compare("engram_hash", hashes.view({-1}), at::tensor({1, 1, 1, 2, 2, 2, 4, 5, 5}, i64));
    engram_commit(history, saved, slots, begin, at::tensor({3}, i32), loc);
    compare("engram_history", history[1], ids);
    auto packed = at::full({1, 16}, 0x92, f.dtype(at::kByte)),
         scale = at::full({1, 1}, 128, f.dtype(at::kByte));
    auto vals = at::empty({3, 32}, b);
    engram_gather(packed, scale, ids, {}, vals, 3);
    compare("engram_mxfp4", vals[1], at::tensor({2, -1}, i32).repeat({16}));
    compare("engram_shard", vals[2], at::zeros_like(vals[2]));
    auto fp8 = at::arange(256, f).remainder(8).sub(4).view({1, 256}).to(at::kFloat8_e4m3fn);
    auto vec = at::empty({3, 256}, b);
    engram_gather(fp8, at::full({1, 8}, 128, f.dtype(at::kByte)), ids, at::tensor({1, 2, 0}, i64), vec, 3);
    compare("engram_fp8_permute", vec[2], fp8.to(at::kFloat)[0] * 2);
    compare("engram_fp8_shard", vec.narrow(0, 0, 2), at::zeros({2, 256}, b));
    auto residual = at::randn({3, 4, 128}, b), kv = at::randn({3, 5, 128}, b), gain = at::ones({4, 128}, b);
    auto gated = at::empty_like(residual);
    engram_gate(residual, kv.view({3, -1}), gain, gain, ids, gated, 1.e-6, 1.e-6, 3);
    compare("engram_image", gated[1], residual[1]);
    auto xf = residual.to(at::kFloat), kf = kv.narrow(1, 0, 4).to(at::kFloat);
    auto dot = (xf * kf).sum(-1, true) * at::rsqrt(xf.square().mean(-1, true) + 1.e-6) *
               at::rsqrt(kf.square().mean(-1, true) + 1.e-6) / std::sqrt(128.f);
    auto g = at::sigmoid(at::sign(dot) * at::sqrt(at::clamp_min(at::abs(dot), 1.e-6)));
    compare("engram_gate", gated[0], (xf + g * kv.narrow(1, 4, 1))[0].to(at::kBFloat16), 0.016);
  }
  if (deepseek) {
    auto i32 = f.dtype(at::kInt), i64 = f.dtype(at::kLong), u = f.dtype(at::kByte);
    auto tbl = at::arange(16, i32).view({2, 8}), map = at::arange(16, i64) * 3;
    auto slot = at::ones({1}, i64), lens = at::tensor({3}, i32), out = at::empty({1, 4}, i32);
    swa_map(tbl, map, slot, lens, {}, {}, out, 3);
    compare("swa_causal", out.flatten(), at::tensor({30, 27, 24, -1}, i32));
    swa_map(tbl, map, slot, lens, at::tensor({1}, i32), at::zeros({1}, i32), out, 0);
    compare("swa_prompt", out[0].narrow(0, 0, 3), at::tensor({27, 30, 33}, i32));
    auto n = at::empty_like(lens);
    swa_combine(at::tensor({1}, i32).view({1, 1}), at::tensor({8, 9}, i32), at::tensor({2}, i32), lens, lens,
                at::tensor({2}, i32), at::tensor({9}, i32), out, n, 1, 2, 2);
    compare("swa_combine", out.flatten(), at::tensor({3, 10, 11, -1}, i32));
    auto page = at::zeros({1, 2 * 584}, u), deq = at::empty({1, 512}, b);
    page.narrow(1, 576, 448).fill_(56);
    page.narrow(1, 1160, 8).fill_(128);
    dequant_page(page, at::ones({1}, i32), deq, 2, 64, 64);
    compare("page_dequant", deq.narrow(1, 0, 448), at::full({1, 448}, 2, b));
    auto cache = at::arange(264, i32).to(at::kByte).view({1, 264});
    auto keys = at::empty({2, 128}, u), scales = at::empty({2, 4}, u);
    gather_page(cache, at::zeros({1, 1}, i32), at::tensor({2}, i32), keys, scales, 2, 2);
    compare("page_keys", keys.flatten(), cache[0].narrow(0, 0, 256));
    compare("page_scales", scales.flatten(), cache[0].narrow(0, 256, 8));
    auto q = at::randn({3, 32, 128}, b), k = at::randn({35, 128}, b), w = at::randn({3, 32}, b);
    auto scores = at::empty({3, 35}, b);
    index_scores(q, k, w, {}, {}, scores, 0);
    auto ref = (at::relu(at::einsum("bhd,nd->bhn", {q, k})) * w.unsqueeze(-1)).sum(1);
    compare("index_dense", scores, ref, 0.0625);
    auto subset = at::empty({3, 16}, b);
    index_scores(q, k, w, at::ones({3, 1}, i32), at::full({3}, 35, i32), subset, 16);
    compare("index_candidates", subset, scores.narrow(1, 16, 16));
    // Cross both 128-key and score-tail boundaries, comparing against
    // the narrow WMMA path with identical input and rounding order.
    auto keys_wide = at::randn({391, 128}, b);
    auto wide = at::empty({3, 391}, b);
    index_scores(q, keys_wide, w, {}, {}, wide, 0);
    for (int base = 0; base < 391; base += 64) {
      auto count = std::min(64, 391 - base);
      auto small = at::empty({3, count}, b);
      index_scores(q, keys_wide.narrow(0, base, count), w, {}, {}, small, 0);
      compare("index_tile", wide.narrow(1, base, count), small);
    }
    auto more_queries = at::empty({6, 391}, b);
    index_scores(q.repeat({2, 1, 1}), keys_wide, w.repeat({2, 1}), {}, {}, more_queries, 0);
    compare("index_tile_query_tail", more_queries, wide.repeat({2, 1}));
    auto blocks = at::arange(20, i32).flip({0}).repeat({3, 1});
    auto selected = at::empty({3, 160}, f);
    index_scores(q, keys_wide, w, blocks, at::full({3}, 156, i32), selected, 8);
    auto ref_selected = wide.narrow(1, 0, 160).view({3, 20, 8}).flip({1}).reshape({3, 160});
    TORCH_CHECK(at::isneginf(selected.narrow(1, 4, 4)).all().item<bool>());
    compare("index_tile_candidate", selected.narrow(1, 8, 152), ref_selected.narrow(1, 8, 152));
    auto ids = at::tensor({2, 0, 1}, i32).view({1, 3}), fp = at::empty({1, 4}, f);
    index_upcast(at::ones({1, 4}, b), lens, {}, fp);
    index_finish(ids, fp, lens, slot, tbl, out, {}, 2, true);
    compare("page_topk", out.flatten(), at::tensor({4, 5, 6, -1}, i32));
    auto freq = at::zeros({3, 64}, f);
    freq.slice(1, 0, 64, 2).fill_(1);
    auto fake = at::empty_like(q);
    q.fill_(1);
    index_fake(q, freq, fake, false);
    compare("index_rope", fake, q);
    // Opposite FMA contraction rounds this imaginary component to 0.4375
    // in BF16 and then 0.5 in FP4, instead of 0.435546875 and 0.375.
    auto edge = q.clone(), edge_freq = freq.clone();
    edge.select(2, 64).fill_(1.5);
    edge.select(2, 65).fill_(1.125);
    edge_freq.select(1, 0).fill_(-0.496f);
    edge_freq.select(1, 1).fill_(0.663015604019165f);
    index_fake(edge, edge_freq, fake, false);
    compare("index_rope_odd_rounding", fake.select(2, 65), at::full({3, 32}, 0.375, b));
    auto f8 = at::empty_like(q, q.options().dtype(at::kFloat8_e4m3fn)), weights = at::empty({3, 32}, f);
    index_q(q, freq, at::arange(3, i64), at::ones_like(w), f8, weights);
    compare("index_q", f8, at::full(q.sizes(), 256, f));
    index_k(q.select(1, 0).contiguous(), freq, at::arange(3, i64), at::arange(3, i64), at::ones({128}, b),
            cache, 2, 1, 1.e-6);
    compare("index_k", cache.narrow(1, 0, 256).view(at::kFloat8_e4m3fn), at::full({1, 256}, 256, f));
  }
  if (argc == 2) {
    std::string dir = argv[1];
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(dir + "/manifest.json"), dir);
    qvac_grid::PackageKernels kernels(package, 0);
    check_ordered_projections(kernels);
    check_generation_mhc(kernels);
    check_chain_penalties(kernels);
    {
      // Straddle the native chunked-solve threshold in one packed batch.
      // Compare the entire output and the FP32 state with each request alone.
      constexpr int h = 2, d = 128;
      const auto chunk = qvac_grid::native_shapes::kda(d, h)->chunk_tokens;
      const std::vector<std::int64_t> lengths{1, 3 * chunk + 1, chunk - 1};
      const auto n = lengths[0] + lengths[1] + lengths[2];
      auto q = at::randn({1, n, h, d}, b), k = at::randn_like(q), v = at::randn_like(q);
      auto a = at::randn({n, h * d}, b), beta = at::randn({n, h}, b);
      auto al = at::zeros({h}, f), dt = at::zeros({h, d}, f);
      auto state = at::randn({3, h, d, d}, f), ref = state.clone();
      auto slots = at::tensor({2, 0, 1}, f.dtype(at::kInt));
      qvac_grid::KDAKernelDispatcher dispatcher(kernels);
      qvac_grid::AutotuneTable tuning(qvac_grid::json::parse("{}"));
      auto batch = qvac_grid::GatedDeltaBatch::extend(lengths, {0, 0, 0}, slots);
      auto packed = dispatcher.extend(tuning, q, k, v, a, beta, al, dt, state, batch, -5.).output;
      std::int64_t first = 0;
      for (std::size_t i = 0; i < lengths.size(); ++i) {
        const auto count = lengths[i];
        auto single = qvac_grid::GatedDeltaBatch::extend({count}, {0}, slots.narrow(0, i, 1));
        auto expected = dispatcher.extend(tuning, q.narrow(1, first, count), k.narrow(1, first, count),
            v.narrow(1, first, count), a.narrow(0, first, count), beta.narrow(0, first, count),
            al, dt, ref, single, -5.).output;
        TORCH_CHECK(at::equal(packed.narrow(1, first, count), expected), "packed KDA output changed");
        first += count;
      }
      TORCH_CHECK(at::equal(state, ref), "packed KDA state changed");
    }
    if (kernels.find_jit_module("gptq_marlin_bf16_t").size() &&
        kernels.find_jit_module("dsa_kpool_topk_512").size()) {
      // Narrow shared experts split the reduction over multiple CTAs.
      auto weight = at::randint(0, 256, {512, 2048}, f.dtype(at::kByte));
      auto scales = at::full({512, 256}, 0.125, f).to(at::kFloat8_e4m3fn);
      auto w = qvac_grid::prepare_nvfp4_marlin(weight, scales, at::ones({1}, f),
                                               at::kBFloat16, 16, kernels);
      for (int rows : {1, 8, 9, 16, 23, 45, 63, 64, 65, 128, 256, 512}) {
        auto x = at::randn({rows, 4096}, b);
        auto run = [&] { return qvac_grid::apply_nvfp4_marlin(x, w, 512, 4096, {}, kernels); };
        auto ref = run();
        auto expected = at::empty_like(ref);
        auto tmp = at::empty({w.workspace.numel(), 64, 256}, f);
        auto empty = at::empty({0}, f.dtype(at::kInt));
        auto op = kernels.find_jit_module("gptq_marlin_bf16_t");
        qvac_grid::kernel_call(kernels.kernel_function(op, "gptq_marlin_gemm"), x.device(),
            x, w.weight, w.scales, w.global_scale, empty, empty, empty,
            expected, tmp, at::empty({0}, b), w.workspace, int64_t{562949953487106LL},
            true, false, true, false);
        TORCH_CHECK(ref.view(at::kShort).equal(expected.view(at::kShort)),
                    "Marlin FP32 reduction differs at rows=", rows);
        TORCH_CHECK(at::isfinite(ref).all().item<bool>() && ref.abs().max().item<float>() > 0);
        for (int i = 0; i < 20; ++i)
          TORCH_CHECK(run().view(at::kShort).equal(ref.view(at::kShort)), "unstable shared projection");
      }
      // Packed E2M1 0x2 is +1. Check exact products, including padded
      // row tiles, against an independent sum with representable inputs.
      auto ones = qvac_grid::prepare_nvfp4_marlin(at::full_like(weight, 0x22), scales,
          at::ones({1}, f), at::kBFloat16, 16, kernels);
      for (int rows : {1, 8, 13, 27, 46, 55, 64, 65, 128, 256}) {
        auto x = at::randint(-1, 2, {rows, 4096}, f).to(at::kBFloat16);
        auto got = qvac_grid::apply_nvfp4_marlin(x, ones, 512, 4096, {}, kernels);
        auto sum = (x.to(at::kFloat).sum(1, true) * 0.125).to(at::kBFloat16);
        TORCH_CHECK(got.equal(sum.expand_as(got)), "NVFP4 projection value, rows=", rows);
      }
      // A full row tile must keep the same K reduction when batched
      // with other tiles, including at a different global row offset.
      auto wide = qvac_grid::prepare_nvfp4_marlin(
          at::randint(0, 256, {4096, 1024}, f.dtype(at::kByte)),
          at::full({4096, 128}, 0.125, f).to(at::kFloat8_e4m3fn),
          at::ones({1}, f), at::kBFloat16, 16, kernels);
      auto project = [&](const at::Tensor& x) {
        return qvac_grid::apply_nvfp4_marlin(x, wide, 4096, 2048, {}, kernels);
      };
      auto tile = at::randn({64, 2048}, b);
      // Wide decode tiles have fewer K stripes than narrow projections.
      // Compare both the half-tile and full-tile reductions to pinned Marlin.
      for (int rows : {1, 8, 9, 16}) {
        auto x = tile.narrow(0, 0, rows);
        auto ref = project(x), expected = at::empty_like(ref);
        auto tmp = at::empty({wide.workspace.numel(), 64, 256}, f);
        auto empty = at::empty({0}, f.dtype(at::kInt));
        auto op = kernels.find_jit_module("gptq_marlin_bf16_t");
        qvac_grid::kernel_call(kernels.kernel_function(op, "gptq_marlin_gemm"), x.device(),
            x, wide.weight, wide.scales, wide.global_scale, empty, empty, empty,
            expected, tmp, at::empty({0}, b), wide.workspace, int64_t{562949953487106LL},
            true, false, true, false);
        TORCH_CHECK(ref.view(at::kShort).equal(expected.view(at::kShort)),
                    "wide Marlin FP32 reduction differs at rows=", rows);
      }
      auto small = tile.narrow(0, 0, 16);
      TORCH_CHECK(project(small.repeat({2, 1})).equal(project(small).repeat({2, 1})),
                  "Marlin partial tile changed its K partition");
      auto single = project(tile);
      TORCH_CHECK(at::isfinite(single).all().item<bool>() && single.abs().max().item<float>() > 0);
      TORCH_CHECK(project(tile.repeat({4, 1})).equal(single.repeat({4, 1})),
                  "Marlin wide projection depends on batch placement");
      std::cout << "ordered shared projection passed" << std::endl;
      qvac_grid::TopkV2Ops selector(*package, 0);
      const auto opts = f.dtype(at::kInt);
      for (int count : {4096, 16384, 32768}) {
        auto lengths = at::full({8}, count, opts);
        auto plan = selector.plan(lengths);
        auto seq = lengths * 4 + 2;
        auto pages = at::arange(count * 4 + 2, opts).flip({0}).repeat({8, 1});
        for (bool tied : {true, false}) {
          auto scores = tied ? at::zeros({8, count}, f) : at::arange(count, f).repeat({8, 1});
          auto start = tied ? 0 : (count - 512) * 4;
          auto expected = at::cat({at::arange(start, start + 2048, opts),
              at::arange(count * 4, count * 4 + 2, opts)}).repeat({8, 1});
          for (bool paged : {false, true}) {
            auto out = at::empty({8, 2051}, opts);
            for (int trial = 0; trial < 5; ++trial) {
              selector.transform_kpool(scores.clone(), lengths, out, 4, seq,
                  paged ? pages : Tensor{}, {}, {}, {}, paged ? plan : Tensor{});
              auto ref = paged ? count * 4 + 1 - expected : expected;
              TORCH_CHECK(out.slice(1, 0, 2050).equal(ref) && out.select(1, 2050).eq(-1).all().item<bool>(),
                          "pooled top-k selection, order or tail changed, count=", count,
                          " tied=", tied, " paged=", paged);
            }
          }
        }
      }
      // DSpark reserves draft slots beyond the logical context. Equal
      // maxima on both sides of the old index boundary must not alias.
      {
        constexpr int boundary = 1 << 20;
        constexpr int columns = boundary + 1024;
        auto scores = at::zeros({2, columns}, f);
        scores.slice(1, boundary - 256, boundary + 512).fill_(1);
        auto lengths = at::full({2}, columns, opts);
        qvac_grid::DeepseekAotOps ops(*package, 0);
        auto out = ops.topk_raw_v2(scores, lengths, selector.plan(lengths), 512);
        auto expected = at::arange(boundary - 256, boundary + 256, opts);
        TORCH_CHECK(std::get<0>(out.sort(1)).equal(expected.repeat({2, 1})),
                    "wide deterministic top-k lost high indices");
      }
      // Selected IDs need not be adjacent or in score order. Check
      // bitmap boundaries, sparse words and the comparison-sort fallback.
      for (int count : {1024, 4128, 32768, 32800}) {
        const int rows = 64;
        auto lengths = at::full({rows}, count, opts);
        auto plan = selector.plan(lengths);
        auto scores = at::randperm(count, opts).to(at::kFloat).repeat({rows, 1});
        auto ids = std::get<1>(scores.topk(512, 1));
        auto logical = std::get<0>(ids.sort(1)).to(at::kInt);
        auto expected = (logical.unsqueeze(2) * 4 + at::arange(4, opts)).reshape({rows, 2048});
        for (bool paged : {false, true}) {
          auto out = at::empty({rows, 2051}, opts);
          auto pages = at::arange(count * 4, opts).flip({0}).repeat({rows, 1});
          selector.transform_kpool(scores.clone(), lengths, out, 4, lengths * 4,
              paged ? pages : Tensor{}, {}, {}, {}, paged ? plan : Tensor{});
          auto ref = paged ? count * 4 - 1 - expected : expected;
          TORCH_CHECK(out.slice(1, 0, 2048).equal(ref) && out.slice(1, 2048).eq(-1).all().item<bool>(),
                      "scattered pooled indices changed, count=", count, " paged=", paged);
        }
      }
      std::cout << "ordered pooled attention passed" << std::endl;
    }
    auto& gemm = kernels.deep_gemm();
    auto r = at::randn({8, 16384}, b) * 0.1;
    auto fn = at::randn({24, 16384}, f) * 0.1;
    const auto fixed = qvac_grid::native_shapes::mhc_prenorm(4096)->splits;
    for (auto split : {fixed, int(qvac_grid::mhc_pre_num_splits(r.size(0), r.size(1), gemm.num_sms()))}) {
      auto hc = gemm.hc_prenorm(r, fn, split);
      compare("DeepGEMM HC dot", hc.dot.sum(0), at::mm(r.to(at::kFloat), fn.t()), 0.02);
      compare("DeepGEMM HC square", hc.square_sum.sum(0), r.to(at::kFloat).square().sum(1), 0.02);
    }
  }
  if (deepseek) {
    for (int split : {16, 64}) {
      auto input = at::randn({129, 20480}, b) * 0.1;
      auto weights = at::randn({24, 20480}, f) * 0.1;
      auto hi = weights.to(at::kBFloat16);
      auto rem = weights - hi.to(at::kFloat);
      auto mid = rem.to(at::kBFloat16);
      auto lo = (rem - mid.to(at::kFloat)).to(at::kBFloat16);
      auto partial = at::empty({split, 129, 24}, f);
      auto square = at::empty({split, 129}, f);
      hc_project(input, hi, mid, lo, partial, square);
      auto rows = input.to(at::kFloat).view({129, split, -1}).transpose(0, 1);
      auto cols = weights.view({24, split, -1}).permute({1, 2, 0});
      compare("HC BF16x3 dot", partial, at::bmm(rows, cols), 0.00006);
      compare("HC BF16x3 square", square, rows.square().sum(-1), 0.0001);
    }
    for (int rows : {1, 6, 7, 16, 17, 24, 29, 32}) {
      auto input = at::randn({rows, 20480}, b) * 0.1;
      auto weights = at::randn({24, 20480}, f) * 0.1;
      auto partial = at::empty({80, rows, 24}, f), sq = at::empty({80, rows}, f);
      mhc_dot(input.view({rows, 4, 5120}), weights, partial, sq);
      if (rows == 17) {
        auto shifted = [](const at::Tensor& data) {
          auto storage = at::empty({data.numel() + 1}, data.options());
          return storage.narrow(0, 1, data.numel()).view_as(data).copy_(data);
        };
        auto other = at::empty_like(partial), sums = at::empty_like(sq);
        mhc_dot(shifted(input).view({rows, 4, 5120}), shifted(weights), other, sums);
        TORCH_CHECK(at::equal(partial, other) && at::equal(sq, sums), "unaligned HC projection mismatch");
      }
      auto a = input.to(at::kFloat).view({rows, 80, 256}).transpose(0, 1);
      auto t = weights.view({24, 80, 256}).permute({1, 2, 0});
      compare("HC decode projection", partial, at::bmm(a, t), 0.00001);
      compare("HC decode square", sq, a.square().sum(-1), 0.00001);
      // A zero 81st split forces the generic path without changing the sum.
      auto padded = at::cat({partial, at::zeros({1, rows, 24}, f)}, 0);
      auto padded_sq = at::cat({sq, at::zeros({1, rows}, f)}, 0);
      auto scale = at::randn({3}, f) * 0.1, base = at::randn({24}, f);
      auto pre = at::empty({rows, 4}, f), post = at::empty_like(pre), mix = at::empty({rows, 16}, f);
      auto rp = at::empty_like(pre), ro = at::empty_like(post), rm = at::empty_like(mix);
      for (bool split : {false, true}) {
        mhc_stats(partial, sq, scale, base, pre, post, mix, 5120, 1.e-6, 1.e-6, 20, split);
        mhc_stats(padded, padded_sq, scale, base, rp, ro, rm, 5120, 1.e-6, 1.e-6, 20, split);
        TORCH_CHECK(at::equal(pre, rp) && at::equal(post, ro) && at::equal(mix, rm),
                    "HC decode stats mismatch for rows=", rows, ", split=", split);
      }
    }
  }
  if (glm) {
    // Force a partial tile, two empty sequences and a non-aligned start.
    // The short reference calls use the FP32 token-by-token recurrence.
    constexpr int n = 355, h = 2, d = 128;
    const int edges[] = {0, 0, 17, 146, 146, n};
    auto ids = at::tensor({4, 3, 1, 5, 2}, f.dtype(at::kLong));
    auto offsets = at::tensor({0, 0, 17, 146, 146, n}, f.dtype(at::kInt));
    auto q = at::randn({1, n, h, d}, b), k = at::randn_like(q), v = at::randn_like(q);
    auto a = at::randn({n, h * d}, b), beta = at::randn({n, h}, b);
    auto al = at::zeros({h}, f), dt = at::zeros({h, d}, f);
    dt[1].fill_(-6.f);
    auto state = at::randn({6, h, d, d}, f) * 0.1, ref = state.clone();
    auto result = at::empty_like(v), expected = at::empty_like(v);
    kda(q, k, v, a, beta, al, dt, state, ids, offsets, result, true, -5.f, {}, {}, {}, {}, {}, {}, {}, {});
    auto repeat_state = ref.clone(), repeat_result = at::empty_like(result);
    kda(q, k, v, a, beta, al, dt, repeat_state, ids, offsets, repeat_result, true, -5.f,
        {}, {}, {}, {}, {}, {}, {}, {});
    TORCH_CHECK(at::equal(result.view(at::kShort), repeat_result.view(at::kShort)) &&
                    at::equal(state.view(at::kInt), repeat_state.view(at::kInt)),
                "KDA chunk output or FP32 state changed on replay");
    for (int i = 0; i < 5; ++i) {
      const int step = std::min(31, qvac_grid::native_shapes::kda(d, h)->chunk_tokens - 1);
      for (int j = edges[i]; j < edges[i + 1]; j += step) {
        const int len = std::min(edges[i + 1] - j, step);
        auto starts = at::tensor({0, len}, f.dtype(at::kInt));
        kda(q.narrow(1, j, len), k.narrow(1, j, len), v.narrow(1, j, len),
            a.narrow(0, j, len), beta.narrow(0, j, len), al, dt, ref, ids.narrow(0, i, 1),
            starts, expected.narrow(1, j, len), true, -5.f, {}, {}, {}, {}, {}, {}, {}, {});
      }
    }
    for (int slot : {0, 4, 5}) compare("kda_tile_untouched", state[slot], ref[slot]);
    auto relative = [](const Tensor& x, const Tensor& y) {
      auto a = x.to(at::kFloat), b = y.to(at::kFloat);
      return ((a - b).norm() / b.norm()).item<float>();
    };
    float y_error = relative(result, expected), state_error = relative(state.slice(0, 1, 4), ref.slice(0, 1, 4));
    std::cout << "kda_tile relative L2 output=" << y_error << " state=" << state_error << std::endl;
    TORCH_CHECK(y_error < 0.01f && state_error < 0.01f, "KDA tiled prefill mismatch");
  }
  {
    // Committing at the end of convolution must match the final verify
    // window, including a partial warp group in the gated normalization.
    auto states = at::randn({2, 128, 3}, b), committed = states.clone();
    auto ids = at::tensor({1}, f.dtype(at::kLong));
    auto x = at::randn({7, 128}, b), w = at::randn({128, 4}, f);
    auto a = at::empty_like(x), z = at::empty_like(x);
    auto windows = at::empty({2, 7, 128, 3}, b);
    kda_conv(x, w, states, ids, windows, ids, a, 7);
    kda_conv(x, w, committed, ids, {}, {}, z, 7);
    TORCH_CHECK(committed[0].equal(states[0]) && committed[1].equal(windows[1][6]) && a.equal(z));
    auto gain = at::randn({128}, b);
    auto y = a.to(at::kFloat);
    gated_norm(a, x, gain, 1.e-6, true);
    compare("gated_sigmoid_tail", a, (y * at::rsqrt(y.square().mean(1, true) + 1.e-6) *
            gain * at::sigmoid(x.to(at::kFloat))).to(at::kBFloat16), 0.015625);
  }
  // Compare the short-grid projections and async residual loads with
  // identical rows in a larger grid. Preserve FP32 sums and BF16 outputs.
  if (glm) for (int splits : {4, 8, 64}) {
    constexpr int n = 137, h = 4096;
    auto r = at::randn({n, 4, h}, b), w = at::randn({h}, b);
    auto dot = at::randn({splits, n, 24}, f), sq = at::rand({splits, n}, f) * 256;
    auto scale = at::rand({3}, f), base = at::rand({24}, f);
    auto fn = at::randn({24, 4 * h}, f);
    if (splits != 64) mhc_dot(r, fn, dot, sq);
    auto run = [&](int rows) {
      auto input = at::empty({rows, h}, b), post = at::empty({rows, 4}, f), combine = at::empty({rows, 16}, f);
      auto x = r.narrow(0, 0, rows);
      auto d = dot.narrow(1, 0, rows).contiguous(), s = sq.narrow(1, 0, rows).contiguous();
      if (splits != 64 && rows < n) {
        mhc_dot(x, fn, d, s);
        TORCH_CHECK(d.equal(dot.narrow(1, 0, rows)) && s.equal(sq.narrow(1, 0, rows)),
                    "mHC projection changed FP32 sums");
      }
      mhc_mix(d, s, x, scale, base, w, input, post, combine, 1.e-6, 1.e-6, 2.f, 20);
      return std::vector<Tensor>{input, post, combine};
    };
    auto ref = run(n);
    for (int rows : {1, 7, 13, 32, 127}) {
      auto staged = run(rows);
      for (int i = 0; i < 3; ++i)
        TORCH_CHECK(staged[i].equal(ref[i].narrow(0, 0, rows)), "mHC residual mismatch");
    }
  }
  if (deepseek) {
    // Cross the fused RMSNorm launch threshold while keeping the reduction
    // of each standalone prompt. Every row must match, even in later slots.
    constexpr int width = 5120;
    const auto* policy = shapes::projection(4 * width);
    const auto rows = (policy->prefill_rows + 1) / 2;
    auto residual = at::randn({2 * rows, 4, width}, b);
    auto pre = at::rand({2 * rows, 4}, f);
    auto gain = at::randn({width}, b);
    auto packed = at::empty({2 * rows, width}, b);
    auto serial = at::empty_like(packed);
    for (int i = 0; i < 2; ++i) {
      hc_combine(residual.narrow(0, i * rows, rows), pre.narrow(0, i * rows, rows),
                 serial.narrow(0, i * rows, rows), gain, 1.e-6);
    }
    hc_combine(residual, pre, packed, gain, 1.e-6, rows);
    TORCH_CHECK(packed.equal(serial), "packed HC normalization changed standalone rows");
  }
  std::cout << "native MoE checks passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
