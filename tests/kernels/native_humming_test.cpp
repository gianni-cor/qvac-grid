// One H100. Exercise the linked device functions at every tuning boundary
// with a patterned FP4 dot product, signed rows and columns, and per-expert scales.
#include "qvac_grid/layers/moe/humming_launcher.h"
#include "native_shapes.h"
#include <ATen/ATen.h>
#include <cuda_runtime_api.h>
#include <bit>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace qvac_grid::humming;

void exercise(bool up, bool fp8, int width, int local = 0) {
  const bool indexed = !local && width != 2304;
  const bool draft = width == 288;
  const int experts = local ? local : draft ? 128 : indexed ? 384 : 48;
  const int hidden = local ? 4096 : 5120;
  const int n = up ? 2 * width : hidden, k = up ? hidden : width;
  const auto entry = std::string(R"({"device_name":"NVIDIA H100 80GB HBM3",)") +
      (indexed ? R"("gemm_type":"indexed",)" : R"("gemm_type":"grouped_contiguous",)") +
      R"("param_dtype":"bfloat16","use_f16_accum":false,"has_bias":false,"input_top_k":)" + (local ? "8," : draft ? "3," : "6,") +
      R"("input_activation":"silu","input_limit":10,"fuse_down":true,"num_experts":)" + std::to_string(experts) + "," +
      (up ? R"("sublayer":"w13",)" : R"("sublayer":"w2",)") +
      (draft ? R"("quant_method":"mxfp4","activation_bits":16,)" :
       fp8 ? R"("quant_method":"mxfp4","activation_bits":8,)" : R"("quant_method":"nvfp4","activation_bits":16,)") +
      R"("shape_n":)" + std::to_string(n) + R"(,"shape_k":)" + std::to_string(k) + "}";
  bool rejected = false;
  try { (void)native_plan(entry, 114); } catch (const std::invalid_argument&) { rejected = true; }
  TORCH_CHECK(rejected);
  const auto plan = native_plan(entry, 132);
  HummingGemm gemm(plan, 0);
  const auto gpu = at::TensorOptions().device(at::kCUDA);
  const auto ints = gpu.dtype(at::kInt);
  const int rows = (indexed ? 48 : experts) * 8;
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
  auto expected = (signs * (2.5f * k) * (indexed ? scales[draft ? 0 : 1] : scales.repeat_interleave(8))).view({rows, 1}) *
                  (1 - 2 * columns.narrow(0, 0, n)).to(at::kFloat);
  auto pattern = at::arange(k, ints).remainder(8).ge(4).to(at::kFloat) + 1;
  op.a = (signs.view({rows, 1}) * pattern).to(fp8 ? at::kFloat8_e4m3fn : at::kBFloat16);
  if (fp8) op.as = at::ones({rows, k / 128}, gpu.dtype(at::kFloat));
  const auto align_rows = [&](GemmOperands& args, int count) {
    const auto block = gemm.kernel_data(args.valid_shape_m).block_shape_m;
    const auto blocks = (count + block - 1) / block;
    args.sorted_ids = at::arange(blocks * block, ints).clamp_max(count);
    args.expert_ids = at::ones({blocks}, ints);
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
  if (local || draft || (fp8 && !indexed)) {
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
      if (local && plan.at("intervals").array().size() > 1) {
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
    const auto count = m * (up && !indexed ? 6 : 1);
    auto input = at::ones({m, up ? k : 2 * k}, gpu.dtype(at::kBFloat16));
    if (!up) {
      input.narrow(1, 0, k).fill_(15.f);
      input.narrow(1, k, k).fill_(-12.f);
    }
    auto map = up && !indexed ? at::arange(count, ints) : at::Tensor{};
    auto [values, scale] = gemm.quantize_input(input, at::full({1}, count, ints), map, count);
    auto restored = values.to(at::kFloat).view({count, k / 128, 128}) * scale.unsqueeze(-1);
    const float ref = up ? 1.f : -100.f;  // BF16 SiLU(10) rounds to 10.
    TORCH_CHECK((restored - ref).abs().max().item<float>() < 1e-4f);
  }
  std::cout << "width=" << width << " " << (up ? "w13" : "w2") << " bits=" << (fp8 ? 8 : 16)
            << " GEMM=" << plan.at("intervals").array().size()
            << " quant=" << plan.at("quant_intervals").array().size() << std::endl;
}
}  // namespace

int main() {
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 9 || p.multiProcessorCount != 132) return 77;
  const bool glm = qvac_grid::native_shapes::routing(8, 36) != nullptr;
  if (glm)
    for (int local : {36, 72})
      for (bool up : {true, false}) exercise(up, false, 2048, local);
  if (!qvac_grid::native_shapes::routing(6, 48)) return glm ? 0 : 77;
  for (bool up : {true, false}) exercise(up, false, 288);
  for (bool fp8 : {false, true})
    for (bool up : {true, false})
      for (int width : {2304, 256, 384}) exercise(up, fp8, width);
}
