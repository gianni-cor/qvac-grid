#include "qvac_grid/layers/moe/native_humming.h"
#include "qvac_grid/utils/json.h"

#include <stdexcept>
#include <string>

namespace qvac_grid::humming {

// These specializations bake in the layout, shard shapes, scatter width,
// SwiGLU cap and FP4 scale representations. Reject all other requests.
json::Value native_plan(const std::string& entry_json, int sms) {
  using V = json::Value;
  const auto entry = json::parse(entry_json);
  const auto bits = entry.at("activation_bits").integer();
  const auto& layer = entry.at("sublayer").string();
  const bool fp8 = bits == 8;
  const bool indexed = entry.at("gemm_type").string() == "indexed";
  const bool draft = indexed && entry.at("num_experts").integer() == 128;
  const auto experts = entry.at("num_experts").integer();
  const auto width = layer == "w13" ? entry.at("shape_n").integer() / 2 : entry.at("shape_k").integer();
  const auto unsupported = [&] {
    throw std::invalid_argument("No native Humming plan for " + entry_json +
                                " on " + std::to_string(sms) + " SMs");
  };
  if (sms != 132 || !entry.at("device_name").string().starts_with("NVIDIA H100") ||
      (bits != 16 && !fp8) || (layer != "w13" && layer != "w2") ||
      entry.at("quant_method").string() != (fp8 || draft ? "mxfp4" : "nvfp4") ||
      entry.at("param_dtype").string() != "bfloat16" ||
      (!indexed && entry.at("gemm_type").string() != "grouped_contiguous") ||
      (draft && (fp8 || width != 288)) || (indexed && !draft && width != 256 && width != 384) ||
      entry.at("has_bias").boolean() || entry.at("use_f16_accum").boolean() ||
      entry.object().contains("channel_global") ||
      entry.at("input_activation").string() != "silu" ||
      !entry.at("input_limit").is_number() || entry.at("input_limit").number() != 10 ||
      !entry.at("fuse_down").boolean()) unsupported();

  static const auto plans = json::parse(native_tuning());
  auto key = layer + "_" + std::to_string(bits);
  if (indexed) key += "_" + std::to_string(width);
  const auto grouped = key + "_ep" + std::to_string(experts);
  if (!indexed && plans.object().contains(grouped)) key = grouped;
  if (!plans.object().contains(key)) unsupported();
  const auto& plan = plans.at(key);
  const auto top_k = plan.object().contains("top_k") ? plan.at("top_k").integer() : (draft ? 3 : 6);
  if (entry.at("input_top_k").integer() != top_k || plan.at("indexed").boolean() != indexed) unsupported();
  const auto pad_n = draft ? plan.at("pad_n").integer() : 0;
  const auto pad_k = draft ? plan.at("pad_k").integer() : 0;
  if (entry.at("shape_n").integer() != plan.at("n").integer() - pad_n ||
      entry.at("shape_k").integer() != plan.at("k").integer() - pad_k ||
      entry.at("num_experts").integer() != plan.at("experts").integer()) unsupported();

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
  result.emplace("weight_scale_group_size", V(std::int64_t{fp8 || draft ? 32 : 16}));
  result.emplace("repack", V(V::Object{{"interleave_mode", V(std::int64_t{fp8 ? 2 : 3})}}));
  return V(std::move(result));
}
}  // namespace qvac_grid::humming
