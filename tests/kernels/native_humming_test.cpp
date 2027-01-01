// One GPU. Exercise the linked device functions at every tuning boundary
// with a patterned FP4 dot product, signed rows and columns, and per-expert scales.
#include "qvac_grid/layers/moe/humming_launcher.h"
#include "native_shapes.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/ATen.h>
#include <cuda_runtime_api.h>
#include <bit>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace qvac_grid::humming;

void exercise(const qvac_grid::json::Value& spec, const cudaDeviceProp& device, int ordinal) {
  using V = qvac_grid::json::Value;
  const bool indexed = spec.at("indexed").boolean();
  const bool up = spec.at("sublayer").string() == "w13";
  const bool fp8 = spec.at("bits").integer() == 8;
  const bool draft = !fp8 && spec.at("quant_method").string() == "mxfp4";
  const bool grouped = !indexed && !fp8 && !spec.at("stream_k").boolean();
  const int experts = spec.at("experts").integer(), top_k = spec.at("top_k").integer();
  const int n = spec.at("n").integer() - spec.at("pad_n").integer();
  const int k = spec.at("k").integer() - spec.at("pad_k").integer();
  const auto entry = qvac_grid::http_json::serialize_json(V(V::Object{
      {"device_name", V(std::string(device.name))}, {"gemm_type", V(std::string(
          indexed ? "indexed" : "grouped_contiguous"))},
      {"param_dtype", V(std::string("bfloat16"))}, {"use_f16_accum", V(false)}, {"has_bias", V(false)},
      {"input_top_k", spec.at("top_k")}, {"input_activation", V(std::string("silu"))},
      {"input_limit", spec.at("input_limit")}, {"fuse_down", V(true)}, {"num_experts", spec.at("experts")},
      {"sublayer", spec.at("sublayer")}, {"quant_method", spec.at("quant_method")},
      {"activation_bits", spec.at("bits")}, {"shape_n", V(std::int64_t{n})}, {"shape_k", V(std::int64_t{k})}}));
  bool rejected = false;
  try { (void)native_plan(entry, 0); } catch (const std::invalid_argument&) { rejected = true; }
  TORCH_CHECK(rejected);
  const auto plan = native_plan(entry, device.multiProcessorCount);
  HummingGemm gemm(plan, ordinal);
  const auto gpu = at::TensorOptions().device(at::kCUDA);
  const auto ints = gpu.dtype(at::kInt);
  const int rows = (indexed ? std::min(experts, 48) : experts) * 8;
  // One packed word is four 1s followed by four 2s. Odd columns
  // have every FP4 sign bit set. Vary signs by column to test the
  // repack permutation and GEMM output orientation together.
  const auto padded_n = gemm.shape_n(), padded_k = gemm.shape_k();
  auto columns = at::arange(padded_n, ints).remainder(2);
  auto packed = (columns * std::bit_cast<std::int32_t>(0x88888888u)).bitwise_xor(0x44442222)
                    .view({1, padded_n, 1}).expand({experts, padded_n, padded_k / 8}).contiguous();
  if (padded_k > k) packed.narrow(2, k / 8, (padded_k - k) / 8).zero_();
  const int groups = padded_k / (fp8 || draft ? 32 : 16);
  if (fp8) gemm.preprocess_weight(packed, at::zeros({experts, n, groups}, gpu.dtype(at::kByte)));
  GemmOperands op;
  op.b = gemm.repack_weight(packed);
  op.bs = at::full({experts, groups, padded_n}, draft ? 127 : fp8 ? 1 : 56, gpu.dtype(at::kByte))
              .view(fp8 || draft ? at::kFloat8_e8m0fnu : at::kFloat8_e4m3fn);
  auto scales = at::arange(experts, ints).remainder(2).add(1).to(at::kFloat);
  if (!draft) op.bs2 = scales * (fp8 ? 0.5f : 1.f);
  if (!indexed) op.expert_layout = at::arange(experts + 1, ints) * 8;
  op.locks = at::zeros({1024}, ints);
  auto signs = (at::arange(rows, ints).remainder(2) * 2 - 1).to(at::kFloat);
  auto expected = (signs * (2.5f * k) * (indexed ? scales[draft || experts == 1 ? 0 : 1] : scales.repeat_interleave(8))).view({rows, 1}) *
                  (1 - 2 * columns.narrow(0, 0, n)).to(at::kFloat);
  auto pattern = at::arange(k, ints).remainder(8).ge(4).to(at::kFloat) + 1;
  op.a = (signs.view({rows, 1}) * pattern).to(fp8 ? at::kFloat8_e4m3fn : at::kBFloat16);
  if (fp8) op.as = at::ones({rows, k / 128}, gpu.dtype(at::kFloat));
  const auto align_rows = [&](GemmOperands& args, int count) {
    const auto block = gemm.kernel_data(args.valid_shape_m).block_shape_m;
    const auto blocks = (count + block - 1) / block;
    args.sorted_ids = at::arange(blocks * block, ints).clamp_max(count);
    args.expert_ids = at::full({blocks}, experts > 1 ? 1 : 0, ints);
    args.num_tokens_padded = at::full({1}, blocks * block, ints);
  };
  for (const auto& interval : plan.at("intervals").array()) {
    // The launcher selects using the estimated valid rows, independently
    // of the actual expert offsets. Keep the fixture small across all bins.
    op.valid_shape_m = interval.at("min").integer() + 1;
    if (indexed) align_rows(op, rows);
    auto output = gemm.launch(op).to(at::kFloat);
    const auto error = (output - expected).abs().max().item<float>();
    TORCH_CHECK(error == 0, "m=", op.valid_shape_m, " k=", k, " fp8=", fp8,
                " error=", error, " first=", output[0][0].item<float>());
  }
  if (grouped || draft || (fp8 && !indexed)) {
    // A sparse expert batch can split one tile across many CTAs. Unlike
    // the integral fixture above, these sums expose BF16 addition order.
    auto sample = op;
    at::Tensor first_input, first_scale, first_output;
    for (int active : {1, 3, 8, 24, 93}) {
      auto values = at::randn({active, k}, gpu.dtype(at::kBFloat16));
      sample.a = fp8 ? values.to(at::kFloat8_e4m3fn) : values;
      if (fp8) sample.as = at::rand({active, k / 128}, gpu.dtype(at::kFloat));
      if (fp8) {
        // Keep expert zero's row unchanged as other experts gain work.
        // A different Stream-K partition can change the rounded result
        // even when every partition reduces its partials in order.
        if (first_input.defined()) {
          sample.a[0].copy_(first_input);
          (*sample.as)[0].copy_(first_scale);
        } else {
          first_input = sample.a[0].clone();
          first_scale = (*sample.as)[0].clone();
        }
      }
      sample.valid_shape_m = active;
      if (indexed) {
        align_rows(sample, active);
      } else {
        auto offsets = at::arange(experts + 1, ints).clamp_max(active);
        offsets[experts].fill_(active);
        sample.expert_layout = offsets;
      }
      const auto ref = gemm.launch(sample);
      TORCH_CHECK(at::isfinite(ref).all().item<bool>() && ref.abs().max().item<float>() > 0);
      if (fp8) {
        if (!first_output.defined()) first_output = ref[0].clone();
        TORCH_CHECK(at::equal(ref[0].view(at::kShort), first_output.view(at::kShort)),
                    "neighboring routes changed the first expert row, rows=", active, " up=", up);
      }
      if (grouped && plan.at("intervals").array().size() > 1) {
        // A grouped eager launch may reserve all route slots and select
        // a different tile from the exact-size launch. Only the device
        // offsets describe live rows, even if all other experts are idle.
        auto padded = sample;
        padded.valid_shape_m = plan.at("intervals").array()[1].at("min").integer() + 1;
        padded.a = at::zeros({2 * padded.valid_shape_m + active, k}, sample.a.options());
        padded.a.narrow(0, 0, active).copy_(sample.a);
        auto got = gemm.launch(padded).narrow(0, 0, active);
        TORCH_CHECK(at::equal(got.view(at::kShort), ref.view(at::kShort)),
                    "estimated route count changed a live row, rows=", active, " up=", up, " ep=", experts);
      }
      for (int trial = 0; trial < 20; ++trial) {
        const auto got = gemm.launch(sample);
        TORCH_CHECK(at::equal(got.view(at::kShort), ref.view(at::kShort)),
                    "non-repeatable Stream-K output, fp8=", fp8, " rows=", active, " up=", up, " ep=", experts);
      }
    }
  }
  for (const auto& q : plan.at("quant_intervals").array()) {
    const auto m = q.at("lo").integer() + 1;
    const auto count = m * (up && !indexed ? top_k : 1);
    auto input = at::ones({m, up ? k : 2 * k}, gpu.dtype(at::kBFloat16));
    if (!up) {
      input.narrow(1, 0, k).fill_(15.f);
      input.narrow(1, k, k).fill_(-12.f);
    }
    auto map = up && !indexed ? at::arange(count, ints) : at::Tensor{};
    auto [values, scale] = gemm.quantize_input(input, at::full({1}, count, ints), map, count);
    auto restored = values.to(at::kFloat).view({count, k / 128, 128}) * scale.unsqueeze(-1);
    const float limit = spec.at("input_limit").integer();
    const float gate = std::min(15.f, limit);
    const float silu = at::BFloat16(gate / (1.f + std::exp(-gate)));
    const float ref = up ? 1.f : float(at::BFloat16(-silu * std::min(12.f, limit)));
    TORCH_CHECK((restored - ref).abs().max().item<float>() < 1e-4f);
  }
  std::cout << "n=" << n << " k=" << k << " " << (up ? "w13" : "w2") << " bits=" << (fp8 ? 8 : 16)
            << " GEMM=" << plan.at("intervals").array().size()
            << " quant=" << plan.at("quant_intervals").array().size() << std::endl;
}
}  // namespace

int main() {
  int ordinal;
  cudaDeviceProp device{};
  if (cudaGetDevice(&ordinal) != cudaSuccess || cudaGetDeviceProperties(&device, ordinal) != cudaSuccess)
    return 77;
  const auto plans = qvac_grid::json::parse(qvac_grid::humming::native_tuning());
  bool exercised = false;
  for (const auto& [name, plan] : plans.object()) {
    if (device.multiProcessorCount != plan.at("sms").integer() ||
        !std::string_view(device.name).starts_with(plan.at("device_prefix").string())) continue;
    qvac_grid::native_shapes::active_model = plan.at("profile").integer();
    exercise(plan, device, ordinal);
    exercised = true;
  }
  return exercised ? 0 : 77;
}
