// Feed the real selector generated tuning without linking CUDA kernels.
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
