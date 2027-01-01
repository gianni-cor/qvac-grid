// Exercise native lookups without a compiler or sidecar. Each profile can
// run its own cases even if the other models were omitted from the build.
#include "native_shapes.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/hyperconnection/mhc_splits.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include <filesystem>
#include <iostream>

namespace {
using at::Tensor;
void compare(const char* label, const Tensor& actual, const Tensor& ref, double tolerance = 0) {
  const auto error = (actual.to(at::kFloat) - ref.to(at::kFloat)).abs().max().item<float>();
  std::cout << label << " max_abs=" << error << std::endl;
  TORCH_CHECK(error <= tolerance, label, " error ", error);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::invalid_argument("expected the SM90 package root");
  const auto package = [&](const char* name) {
    auto dir = std::filesystem::path(argv[1]) / name;
    return std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(dir / "manifest.json"), dir);
  };
  const bool glm = qvac_grid::native_shapes::mhc(4096) &&
      std::filesystem::exists(std::filesystem::path(argv[1]) / "glm5_next/manifest.json");
  const bool deepseek = qvac_grid::native_shapes::projection(20480) &&
      std::filesystem::exists(std::filesystem::path(argv[1]) / "deepseek_v41_tp8/manifest.json");
  if (!glm && !deepseek) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: package and native DeepGEMM profile required\n";
    return 0;
  }
  at::manual_seed(7);
  const auto f = at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
  const auto b = f.dtype(at::kBFloat16);
  if (glm) {
    qvac_grid::PackageKernels kernels(package("glm5_next"), 0);
    auto& gemm = kernels.deep_gemm();
    auto fn = at::randn({24, 16384}, f) * 0.1;
    for (std::int64_t rows = 1, previous = 0; ; rows += 64) {
      const auto split = qvac_grid::mhc_pre_num_splits(rows, fn.size(1), gemm.num_sms());
      if (split == previous) continue;
      previous = split;
      auto r = at::randn({rows, fn.size(1)}, b) * 0.1;
      auto hc = gemm.hc_prenorm(r, fn, split);
      compare("DeepGEMM HC dot", hc.dot.sum(0), at::mm(r.to(at::kFloat), fn.t()), 0.02);
      compare("DeepGEMM HC square", hc.square_sum.sum(0), r.to(at::kFloat).square().sum(1), 0.02);
      if (split == 1) break;
    }
    // A speculative batch can cross several 32-row scheduling buckets.
    const auto ints = f.dtype(at::kInt);
    for (int rows : {1024, 1025, 4097, 58112}) {
      auto plan = gemm.get_paged_mqa_logits_metadata(at::full({rows, 1}, 256, ints));
      auto sm = at::arange(gemm.num_sms() + 1, ints);
      auto expected = sm * (rows / gemm.num_sms()) +
          (sm - (gemm.num_sms() - rows % gemm.num_sms())).clamp_min(0);
      TORCH_CHECK(plan.select(1, 0).equal(expected) && plan.select(1, 1).eq(0).all().item<bool>());
    }
    for (int heads : {32, 64}) {
      auto q = at::ones({4, heads, 128}, f).to(at::kFloat8_e4m3fn);
      auto key = at::ones({256, 128}, f).to(at::kFloat8_e4m3fn);
      auto logits = gemm.fp8_mqa_logits(q, key, at::ones({256}, f), at::ones({4, heads}, f),
          at::zeros({4}, ints), at::full({4}, 256, ints), 0, true);
      compare("DeepGEMM MQA", logits, at::full_like(logits, 128 * heads));
      auto cache = at::cat({key.view(at::kByte).view({4, 64 * 128}),
                            at::ones({4, 64}, f).view(at::kByte)}, 1);
      auto lengths = at::full({65, 1}, 256, ints);
      auto plan = gemm.get_paged_mqa_logits_metadata(lengths);
      auto paged = gemm.fp8_paged_mqa_logits(q[0].view({1, 1, heads, 128}).repeat({65, 1, 1, 1}),
          cache, at::ones({65, heads}, f), lengths, at::arange(4, ints).repeat({65, 1}), plan, 256);
      compare("DeepGEMM paged MQA", paged, at::full_like(paged, 128 * heads));
    }
  }
  if (deepseek) {
    qvac_grid::PackageKernels kernels(package("deepseek_v41_tp8"), 0);
    auto& gemm = kernels.deep_gemm();
    for (auto split : {8, 16}) {
      auto input = at::randn({129, 20480}, b) * 0.1;
      auto weights = at::randn({24, 20480}, f) * 0.1;
      auto high = at::bitwise_and(weights.view(at::kInt), -8192).view(at::kFloat);
      auto hi = gemm.hc_prenorm(input, high, split);
      auto lo = gemm.hc_prenorm(input, weights - high, split);
      compare("DeepSeek compensated HC dot", (hi.dot + lo.dot).sum(0),
              at::mm(input.to(at::kFloat), weights.t()), 0.0001);
      compare("DeepSeek HC square", hi.square_sum.sum(0), input.to(at::kFloat).square().sum(1), 0.002);
    }
    // Exercise every kernel selected at startup for the full-width DeepSeek
    // shared expert projections as well as a representative attention GEMM.
    gemm.set_fp8_precompile(qvac_grid::deep_gemm_precompile_m_list(8192, false));
    for (auto [n, k] : {std::pair{1280, 5120}, std::pair{4608, 5120}, std::pair{5120, 2304}}) {
      auto rhs = (at::randn({n, k}, b) * 0.1).to(at::kFloat8_e4m3fn);
      for (int rows : {16, 128, 512}) {
        auto lhs = (at::randn({rows, k}, b) * 0.1).to(at::kFloat8_e4m3fn);
        auto y = gemm.fp8_gemm(lhs, at::ones({k / 32, rows}, f).t(), rhs,
                               at::ones({n / 32, k / 32}, f), 32);
        auto ref = at::mm(lhs.to(at::kFloat), rhs.to(at::kFloat).t()).to(at::kBFloat16);
        compare("DeepGEMM FP8", y, ref, 0.03125);
        auto sa = at::rand({rows, k / 32}, f), sb = at::rand({n / 32, k / 32}, f);
        auto scaled = gemm.fp8_gemm(lhs, sa.t().contiguous().t(), rhs, sb, 32);
        auto alternate = gemm.fp8_gemm(lhs, sa, rhs, sb.t().contiguous().t(), 32);
        compare("DeepGEMM FP8 scale layouts", alternate, scaled);
      }
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
