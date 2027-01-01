// Configure-time CPU tool. Emit exactly the argument spelling used for lookup.
#include "qvac_grid/kernels/deep_gemm_sm90.h"
#include "qvac_grid/layers/hyperconnection/mhc_splits.h"

#include <iostream>
#include <set>
#include <stdexcept>

int main() try {
  std::string op;
  std::int64_t sms, n, k;
  while (std::cin >> op >> sms >> n >> k) {
    if (op == "fp8") {
      const auto variants = qvac_grid::deep_gemm_sm90_fp8_variants(n, k, sms);
      if (variants.empty()) throw std::invalid_argument("no FP8 tile fits");
      for (const auto& args : variants) {
        std::cout << "sm90_fp8_gemm_1d2d_impl";
        for (const auto& arg : args) std::cout << ' ' << arg;
        std::cout << '\n';
      }
      std::cout << "transpose_fp32 512 64 " << k / 32 << " 128\n";
    } else if (op == "schedule") {
      // One uint32 prefix per row. Keep fine-grained buckets for small
      // batches, then double up to the device's per-block shared memory.
      constexpr auto capacity = qvac_grid::kSm90SharedCapacity / 4;
      if (n > capacity) throw std::invalid_argument("MQA schedule exceeds SM90 capacity");
      for (std::int64_t rows = 32; ; rows = rows < n ? rows + 32 : std::min(capacity, rows * 2)) {
        std::cout << "sched::sm90_paged_mqa_logits_metadata " << rows << " 256 " << sms << " false\n";
        if (rows == capacity) break;
      }
    } else if (op == "prenorm") {
      // n is zero for adaptive selection, otherwise a fixed projection split.
      std::set<std::int64_t> splits;
      if (n) {
        splits.insert(n);
      } else {
        // Once the grid reaches the SM count, every larger M also uses one split.
        for (std::int64_t m = 1; ; m += 64) {
          const auto split = qvac_grid::mhc_pre_num_splits(m, k, sms);
          splits.insert(split);
          if (split == 1) break;
        }
      }
      for (auto split : splits)
        std::cout << "sm90_tf32_hc_prenorm_gemm_impl 24 " << k << " 64 32 64 "
                  << split << " 128 12 128 128\n";
    } else {
      throw std::invalid_argument("unsupported SM90 operation " + op);
    }
  }
  return !std::cin.eof();
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
