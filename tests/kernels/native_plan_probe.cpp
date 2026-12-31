// Feed the real selector generated tuning without linking CUDA kernels.
#include "native_shapes.h"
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
  if (argc != 2) return 1;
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
