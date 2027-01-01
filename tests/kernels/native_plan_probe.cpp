// Feed the real selector generated tuning without linking CUDA kernels.
#include "native_shapes.h"
#include "qvac_grid/layers/moe/humming_grouped_rows.h"
#include "qvac_grid/layers/moe/native_humming.h"
#include "qvac_grid/utils/json.h"

#include <fstream>
#include <iostream>
#include <iterator>

namespace qvac_grid::humming {
std::string tuning;
const char* native_tuning() { return tuning.c_str(); }
}  // namespace qvac_grid::humming

int main(int argc, char** argv) {
  using namespace qvac_grid::humming;
  namespace shapes = qvac_grid::native_shapes;
  static_assert(shapes::ordered_bf16(4096, 288)->min_rows == 320);
  static_assert(shapes::ordered_bf16(4096, 288)->min_input_rows == 2);
  static_assert(shapes::ordered_bf16(16384, 4096)->min_input_rows == 1);
  static_assert(shapes::ordered_bf16(16384, 4096)->min_rows == 24);
  static_assert(shapes::ordered_bf16(4096, 128)->min_rows == 832);
  static_assert(!shapes::ordered_bf16(2048, 288) && !shapes::ordered_bf16(4096, 256));
  constexpr auto routes = *shapes::routing(8, 36);
  constexpr qvac_grid::HummingRouting routing{routes.min_slots, routes.slots, routes.experts,
                                             routes.wide_slots, routes.wide_experts};
  using Kernel = qvac_grid::HummingRouting::Kernel;
  static_assert(routing.select(32, 36) == Kernel::sort && routing.select(33, 36) == Kernel::mapped);
  static_assert(routing.select(4096, 36) == Kernel::mapped && routing.select(4097, 36) == Kernel::sort);
  static_assert(routing.select(2048, 72) == Kernel::wide && routing.select(2049, 72) == Kernel::sort);
  static_assert(shapes::mhc(4096)->ffn_rows == 32 && shapes::mhc(4096)->fused_rows == 32);
  static_assert(shapes::mhc_prenorm(4096)->splits == 4 && !shapes::mhc_prenorm(5120));
  static_assert(shapes::norm_threads(3072) == 64 && shapes::norm_threads(3073) == 128);
  static_assert(!shapes::shifted_rms(3072) && shapes::shifted_rms(6144) && !shapes::shifted_rms(6152));
  const auto* policy = shapes::projection(20480);
  if (!policy || policy->decode_splits() != 80 || shapes::projection(20481)) return 1;
  bool matched = false;
  shapes::tensor(5120, [&]<int H>(const auto& p, bool valid) {
    matched = H == 5120 && valid && p.prefill_rows == 128;
  }, 16);
  if (!matched) return 1;
  matched = false;
  shapes::columns(4096, 4, [&]<int H, int S, int B>() {
    matched = H == 4096 && S == 4 && B == 128;
  });
  if (!matched || !shapes::separate(4096, 64) || shapes::separate(4096, 65)) return 1;
  if (argc != 2 && argc != 3) return 1;
  if (argc == 3 && !shapes::select_model(argv[2])) return 1;
  std::ifstream file(argv[1]);
  tuning.assign(std::istreambuf_iterator<char>(file), {});
  int sms;
  std::string entry;
  while (std::cin >> sms && std::getline(std::cin, entry)) {
    try {
      const auto plan = native_plan(entry, sms);
      for (const char* key : {"shape_n", "shape_k", "pad_shape_n", "pad_shape_k", "weight_scale_group_size"})
        std::cout << plan.at(key).integer() << ' ';
      for (const auto& interval : plan.at("intervals").array())
        std::cout << interval.at("native_index").integer() << ' ';
      std::cout << '\n';
    } catch (const std::invalid_argument&) {
      std::cout << "rejected\n";
    }
  }
}
