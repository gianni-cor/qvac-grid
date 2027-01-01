#include "qvac_grid/layers/moe/native_humming.h"
#include "qvac_grid/utils/json.h"

#include "native_shapes.h"

#include <stdexcept>
#include <string>

namespace qvac_grid::humming {

// These specializations bake in the layout, shard shapes, scatter width,
// SwiGLU cap and FP4 scale representations. Reject all other requests.
json::Value native_plan(const std::string& entry_json, int sms) {
  using V = json::Value;
  const auto entry = json::parse(entry_json);
  const auto bits = entry.at("activation_bits").integer();
  const bool fp8 = bits == 8;
  const auto& layout = entry.at("gemm_type").string();
  const auto unsupported = [&] {
    throw std::invalid_argument("No native Humming plan for " + entry_json +
                                " on " + std::to_string(sms) + " SMs");
  };
  if (entry.at("param_dtype").string() != "bfloat16" ||
      (layout != "indexed" && layout != "grouped_contiguous") ||
      entry.at("has_bias").boolean() || entry.at("use_f16_accum").boolean() ||
      entry.object().contains("channel_global") ||
      entry.at("input_activation").string() != "silu" ||
      !entry.at("input_limit").is_number() ||
      !entry.at("fuse_down").boolean()) unsupported();

  // PackageKernels caches this lookup before capture. Match logical shapes
  // here and return the padded dimensions compiled into the selected kernel.
  static const auto plans = json::parse(native_tuning());
  const V* selected = nullptr;
  for (const auto& [name, candidate] : plans.object()) {
    if (!native_shapes::matches(candidate.at("profile").integer())) continue;
    if (candidate.at("input_limit").number() != entry.at("input_limit").number() ||
        candidate.at("sms").integer() != sms ||
        !entry.at("device_name").string().starts_with(candidate.at("device_prefix").string()) ||
        candidate.at("sublayer").string() != entry.at("sublayer").string() ||
        candidate.at("indexed").boolean() != (layout == "indexed") ||
        candidate.at("bits").integer() != bits ||
        candidate.at("quant_method").string() != entry.at("quant_method").string() ||
        candidate.at("experts").integer() != entry.at("num_experts").integer() ||
        candidate.at("top_k").integer() != entry.at("input_top_k").integer() ||
        candidate.at("n").integer() - candidate.at("pad_n").integer() != entry.at("shape_n").integer() ||
        candidate.at("k").integer() - candidate.at("pad_k").integer() != entry.at("shape_k").integer())
      continue;
    if (selected) throw std::invalid_argument("Ambiguous native Humming plans for " + entry_json);
    selected = &candidate;
  }
  if (!selected) unsupported();
  const auto& plan = *selected;
  const auto pad_n = plan.at("pad_n").integer();
  const auto pad_k = plan.at("pad_k").integer();
  const bool mxfp4 = plan.at("quant_method").string() == "mxfp4";

  V::Array intervals;
  for (const auto& bound : plan.at("bounds").array()) {
    const auto& row = bound.array();
    intervals.emplace_back(V::Object{
        {"min", row.at(0)}, {"max", row.at(1)}, {"num_sms", row.at(2)},
        {"native_index", V(plan.at("offset").integer() + row.at(3).integer())}});
  }
  V::Object result = entry.object();
  result.emplace("intervals", V(std::move(intervals)));
  result.emplace("quant_intervals", plan.at("quant"));
  result.emplace("layer_config", V(entry_json));
  result.at("shape_n") = plan.at("n");
  result.at("shape_k") = plan.at("k");
  result.emplace("pad_shape_n", V(pad_n));
  result.emplace("pad_shape_k", V(pad_k));
  result.emplace("weight_bits", V(std::int64_t{4}));
  result.emplace("weight_scale_group_size", V(std::int64_t{mxfp4 ? 32 : 16}));
  result.emplace("repack", V(V::Object{{"interleave_mode", V(std::int64_t{fp8 ? 2 : 3})}}));
  return V(std::move(result));
}
}  // namespace qvac_grid::humming
