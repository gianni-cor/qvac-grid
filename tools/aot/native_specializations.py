"""Generate native launch cases and plan metadata at configure time."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import re
import struct
import sys

from native_codegen import check_fields, positive, read_spec, write


@lru_cache(maxsize=None)
def load_backend(target):
    # Load code only from a target in the source tree, never the input specs.
    directory = Path(__file__).resolve().parents[2] / "kernels/native"
    if not isinstance(target, str) or not re.fullmatch(r"sm[0-9]+", target):
        raise ValueError(f"unsupported native target {target!r}")
    path = directory / target / "specializations.py"
    if not path.is_file():
        raise ValueError(f"unsupported native target {target!r}: missing {path}")
    spec = spec_from_file_location(f"native_{target}", path)
    backend = module_from_spec(spec)
    spec.loader.exec_module(backend)
    return backend


# Only tuning fields of registered shapes can vary by device. New layouts
# belong to the architecture's model profiles.
SELECTORS = {
    "gdn": ("head_dim", "key_heads"),
    "kda": ("head_dim", "heads"),
    "indexer": ("heads", "head_dim"),
    "pool": ("pool_size",),
    "ordered_mla": ("heads", "latent_dim", "width"),
    "ordered_bf16": ("input_width", "output_width"),
    "routing": ("top_k", "local_experts"),
    "mhc_prenorm": ("width",),
    "mhc": ("width",),
    "vector_reduce": ("top_k",),
    "rms_striped": ("width",),
    "mix4_striped": ("width",),
    "hc_tensor": ("width",),
    "hc_columns": ("width",),
    "shifted_rms": ("min_exclusive",),
    "thresholds": (),
}


THRESHOLDS = ("mhc_vector_min_rows", "marlin_min_k", "marlin_max_n_exclusive",
              "marlin_min_slices", "norm_thread_boundaries")


def entries(profile, key):
    value = profile.get(key, [])
    for row in value if isinstance(value, list) else [value]:
        if not isinstance(row, dict):
            raise ValueError(f"{key} must contain objects")
        yield row


def collect(profiles):
    def rows(key):
        result = []
        for profile in profiles:
            for row in entries(profile, key):
                if row not in result:
                    result.append(row)
        return result
    return rows


def device_profiles(root, device, profiles, registered):
    check_fields("device", device, ("device_prefix", "sms", "overrides", "plans"))
    prefix = device["device_prefix"]
    positive(device["sms"])
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("missing device prefix")
    seen = set()
    overrides = {}
    for filename in device.get("overrides", []):
        path = Path(filename)
        if (len(path.parts) != 3 or path.parts[0] != "devices" or ".." in path.parts
                or path.name not in registered or path.name in seen
                or not (root / path).resolve().is_relative_to((root / "devices").resolve())):
            raise ValueError(f"invalid or duplicate device override {filename!r}")
        seen.add(path.name)
        if path.name in profiles:
            directory = root / path.parent
            override = read_spec(directory, path.name)
            unknown = override.keys() - SELECTORS.keys() - {"humming"}
            if unknown:
                raise ValueError(f"{filename}: unsupported device settings {sorted(unknown)}")
            overrides[path.name] = (directory, override, registered.index(path.name) + 1)

    # Iterate in profile order so a filtered build keeps its usual launch indices.
    for name in profiles:
        if name in overrides:
            yield overrides[name]


def generate(root, output, cxx="c++", *selected):
    spec = read_spec(root, "native.json")
    backend = load_backend(spec["target"])
    check_fields("native", spec, ("target", "profiles", "devices", *THRESHOLDS))
    output.mkdir(parents=True, exist_ok=True)
    names = selected or spec["profiles"]
    if not names or len(set(names)) != len(names) or any(
            Path(name).name != name or name not in spec["profiles"] for name in names):
        raise ValueError(f"expected distinct profiles from native.json, got {names!r}")
    models = root / "models"
    profiles = {name: read_spec(models, name) for name in names}
    defaults = {k: spec[k] for k in THRESHOLDS}
    architectures = {}
    indexed = {}
    for name, profile in profiles.items():
        check_fields(name, profile, (*SELECTORS, "architectures", "deep_gemm", "kv_page"))
        ident = spec["profiles"].index(name) + 1
        indexed[ident] = profile
        aliases = profile.get("architectures")
        if not isinstance(aliases, list) or not aliases:
            raise ValueError(f"{name}: expected nonempty architectures")
        for alias in aliases:
            if not isinstance(alias, str) or not alias or alias in architectures:
                raise ValueError(f"{name}: invalid or duplicate architecture {alias!r}")
            architectures[alias] = ident
        if "thresholds" in profile:
            check_fields("thresholds", profile["thresholds"], THRESHOLDS)
        profile["thresholds"] = defaults | profile.get("thresholds", {})
        for row in entries(profile, "ordered_bf16"):
            # Existing profiles keep the original single-vector GEMV.
            row.setdefault("min_input_rows", 2)
    devices = spec.get("devices", [])
    targets = [(d, list(device_profiles(root, d, profiles, spec["profiles"]))) for d in devices]
    tuning = device_tuning(targets, indexed)
    patched = [{family: list(changes.values())}
               for _, _, policies in tuning for family, changes in policies.items()]
    rows = collect([*profiles.values(), *patched])
    cases = policy_cases(indexed, tuning)
    generate_shapes(architectures, rows, output, tuning, cases)
    backend.validate(rows)
    generate_rms(cases("rms_striped"), output)
    generate_mix(cases("mix4_striped"), output)
    generate_humming(targets, output)
    backend.generate_deep_gemm(devices, profiles.values(), rows, models, output, cxx)


def device_tuning(targets, profiles):
    """Match partial overrides against their own model before merging registries."""
    tuning = []
    for device, overrides in targets:
        changes = {}
        for directory, override, ident in overrides:
            model = profiles[ident]
            for family, keys in SELECTORS.items():
                for patch in entries(override, family):
                    key = tuple(patch.get(k) for k in keys)
                    base = next((r for r in entries(model, family)
                                 if tuple(r.get(k) for k in keys) == key), None)
                    if base is None or any(k in patch and type(patch[k]) is not int for k in keys):
                        raise ValueError(f"{directory}: unknown {family} selector {key}")
                    policies = changes.setdefault(family, {})
                    if (ident, key) in policies:
                        raise ValueError(f"duplicate device {family} selector {key}")
                    policies[ident, key] = base | patch
        if not changes:
            continue
        prefix, sms = device["device_prefix"], device["sms"]
        for other, count, _ in tuning:
            if sms == count and (other.startswith(prefix) or prefix.startswith(other)):
                raise ValueError(f"overlapping prefixes for device tuning: {prefix!r}, {other!r}")
        tuning.append((prefix, sms, changes))
    return tuning


def policy_cases(profiles, tuning):
    """Build mutually exclusive model/device guards, including for template dispatch."""
    variants = {}
    for ident, model in profiles.items():
        base = {}
        for family, keys in SELECTORS.items():
            for row in entries(model, family):
                key = tuple(positive(row[k]) if k in row else None for k in keys)
                if (family, key) in base:
                    raise ValueError(f"duplicate {family} selector {key}")
                base[family, key] = row
        for index, (_, _, changes) in enumerate([("", 0, {}), *tuning]):
            effective = {pair: changes.get(pair[0], {}).get((ident, pair[1]), row)
                         for pair, row in base.items()}
            for (family, key), row in effective.items():
                if family == "mhc_prenorm" and row.get("splits") not in effective.get(
                        ("hc_columns", key), {}).get("splits", []):
                    raise ValueError("fixed mHC prenorm requires a matching column split")
                if family == "hc_tensor" and ("hc_columns", key) in base:
                    raise ValueError(f"duplicate projection width {key}")
                if index and row == base[family, key]:
                    continue
                guard = f"::qvac_grid::native_shapes::matches({ident})"
                if index:
                    guard += f" && ::qvac_grid::native_shapes::device_matches({index})"
                else:
                    for i, (_, _, patches) in enumerate(tuning, 1):
                        if patches.get(family, {}).get((ident, key), row) != row:
                            guard += f" && !::qvac_grid::native_shapes::device_matches({i})"
                variants.setdefault(family, []).append((guard, row))
        for row in entries(model, "kv_page"):
            variants.setdefault("kv_page", []).append((f"matches({ident})", row))
    return lambda family: variants.get(family, [])


def generate_shapes(architectures, rows, output, tuning, cases):
    lines = ["#pragma once", "#include <string_view>", "#include <type_traits>",
             "namespace qvac_grid::native_shapes {",
             "// The rank worker binds once, before creating any scheduler threads.",
             "// Standalone kernel probes can enumerate the entire build.",
             "inline int active_model = 0;",
             "inline bool select_model(std::string_view architecture) {"]
    for alias, ident in architectures.items():
        lines.append(f"  if (architecture == {json.dumps(alias)}) {{ active_model = {ident}; return true; }}")
    lines += ["  return false;", "}",
              "inline constexpr bool matches(int id) {",
              "  return std::is_constant_evaluated() || !active_model || active_model == id;", "}"]

    if tuning:
        lines += ["#define QVAC_GRID_NATIVE_DEVICE_TUNING 1",
                  "int current_device_policy();",
                  "inline constexpr int device_policy(std::string_view name, int sms) {"]
        for index, (prefix, sms, _) in enumerate(tuning, 1):
            lines.append(f"  if (sms == {sms} && name.starts_with({json.dumps(prefix)})) return {index};")
        lines += ["  return 0;", "}",
                  "inline constexpr bool device_matches(int id) {",
                  "  return !std::is_constant_evaluated() && current_device_policy() == id;", "}"]

    def selector(family, fields, optional=None):
        keys = SELECTORS[family]
        name = "".join(word.title() for word in family.split("_"))
        args = ", ".join("long long " + k for k in keys)
        lines.append(f"struct {name} {{ int {', '.join(fields)}; }};")
        body = []
        # Exact selectors precede optional wildcards within each model.
        ordered = sorted(cases(family), key=lambda item: optional not in item[1])
        for i, (guard, row) in enumerate(ordered):
            check_fields(family, row, (*keys, *fields))
            missing = set((*keys, *fields)) - row.keys() - {optional}
            if missing:
                raise ValueError(f"incompatible {family} policy: missing {sorted(missing)}")
            tests = [f"{k} == {positive(row[k])}" for k in keys if k != optional or k in row]
            if family == "vector_reduce":
                if any(type(row[k]) is not bool for k in fields):
                    raise ValueError("vector_reduce layouts must be boolean")
                values = ", ".join(json.dumps(row[k]) for k in fields)
            else:
                values = ", ".join(str(positive(row[k])) for k in fields)
            lines.append(f"inline constexpr {name} {family}_{i}{{{values}}};")
            test = " && ".join([*tests, guard])
            body.append(f"  if ({test}) return &{family}_{i};")
        lines.extend([f"inline constexpr const {name}* {family}({args}) {{", *body, "  return nullptr;", "}"])

    def dispatch(family, keys, source=None):
        args = ", ".join("long long " + k for k in keys)
        lines.append(f"template<class F> inline bool dispatch_{family}({args}, F launch) {{")
        variants = {}
        for guard, row in cases(source or family):
            key = tuple(positive(row[k]) for k in keys)
            variants.setdefault(key, []).append(guard)
        for key, guards in variants.items():
            test = " && ".join(f"{k} == {v}" for k, v in zip(keys, key))
            if family == "kv_page":
                test += " && (" + " || ".join(guards) + ")"
            params = ", ".join(map(str, key))
            lines.append(f"  if ({test}) {{ launch.template operator()<{params}>(); return true; }}")
        lines.extend(["  return false;", "}"])

    selector("vector_reduce", ["packed", "indexed"])
    dispatch("vector_reduce", ["top_k"])
    selector("gdn", ["min_value_heads", "max_prefill_chunk"], "key_heads")
    selector("kda", ["chunk_tokens", "min_packed_tokens", "max_tokens",
             "graph_max_seqs"], "heads")
    dispatch("kda", ["head_dim"])
    dispatch("kda_chunk", ["chunk_tokens"], "kda")
    selector("indexer", ["tensor_min_columns"])
    dispatch("indexer", ["heads", "head_dim"])
    supported = " || ".join(f"(dim == {row['head_dim']} && {guard})"
                            for guard, row in cases("indexer")) or "false"
    lines.append(f"inline constexpr bool index_dim(long long dim) {{ return {supported}; }}")
    for r in rows("kv_page"):
        check_fields("kv_page", r, ("head_dim", "rotary_dim", "scale_group"))
        cols = positive(r["head_dim"]) - positive(r["rotary_dim"])
        if cols <= 0 or cols % positive(r["scale_group"]) or cols % 2:
            raise ValueError("invalid KV page layout")
        if r["head_dim"] + r["rotary_dim"] + cols // r["scale_group"] + 7 > 2147483647:
            raise ValueError("KV row byte count exceeds signed 32-bit indexing")
    dispatch("kv_page", ["head_dim", "rotary_dim", "scale_group"])
    selector("pool", ["head_dim", "page_tokens", "ordered_pools",
             "ordered_max_columns"], "pool_size")
    intervals = []
    for guard, r in cases("shifted_rms"):
        check_fields("shifted_rms", r, ("min_exclusive", "max_width"))
        lo, hi = positive(r["min_exclusive"]), positive(r["max_width"])
        if lo >= hi or hi > 64 * 8 * 12:
            raise ValueError("unsupported shifted RMS interval")
        intervals.append(f"(width > {lo} && width <= {hi} && {guard})")
    lines.append("inline constexpr bool shifted_rms(long long width) { return width % 8 == 0 && (" +
                 (" || ".join(intervals) or "false") + "); }")

    selector("ordered_mla", ["rows"])
    selector("ordered_bf16", ["min_input_rows", "min_rows"])
    for r in rows("ordered_bf16"):
        first = positive(r["min_input_rows"])
        if first >= positive(r["min_rows"]):
            raise ValueError("empty ordered BF16 padding interval")
    selector("routing", ["min_slots", "slots", "experts", "wide_slots", "wide_experts"], "local_experts")
    selector("mhc_prenorm", ["splits"])
    selector("mhc", ["ffn_rows", "fused_rows", "switch_rows", "small_splits", "splits",
                     "post_rows", "vector_min_rows"])
    for r in rows("mhc"):
        if (not r["ffn_rows"] <= r["fused_rows"] <= 32 or r["switch_rows"] > r["fused_rows"] + 1
                or any(r[k] not in (4, 8) for k in ("small_splits", "splits"))):
            raise ValueError("unsupported fused mHC policy")
    lines += ["struct Thresholds {",
              "  int mhc_vector_min_rows, marlin_min_k, marlin_max_n_exclusive, marlin_min_slices;",
              "  int boundaries[3];", "};", "inline constexpr Thresholds thresholds() {"]
    for guard, row in cases("thresholds"):
        check_fields("thresholds", row, THRESHOLDS)
        widths = list(map(positive, row["norm_thread_boundaries"]))
        if len(widths) != 3 or widths != sorted(set(widths)):
            raise ValueError("invalid normalization thread boundaries")
        values = ", ".join(str(positive(row[k])) for k in THRESHOLDS[:-1])
        lines.append(f"  if ({guard}) return {{{values}, {{{', '.join(map(str, widths))}}}}};")
    lines += ["  return {};", "}", "inline constexpr int norm_threads(int width) {",
              "  const auto t = thresholds();",
              "  return width <= t.boundaries[0] ? 32 : width <= t.boundaries[1] ? 64 :",
              "         width <= t.boundaries[2] ? 128 : 256;", "}"]

    tensor, columns = cases("hc_tensor"), cases("hc_columns")
    for _, row in tensor + columns:
        width = positive(row["width"])
        if width % 1024 or width > 2147483647 // 4:
            raise ValueError(f"unsupported projection width {width}")

    lines += ["struct Projection {",
              "  int width, decode_rows, prefill_rows, tf32_switch_rows, small_splits, large_splits;",
              "  int combine_small_rows, combine_first, combine_last;",
              "  constexpr int decode_splits() const { return width * 4 / 256; }",
              "};"]
    lines.append("template<int Width> struct GateScale;")
    lookup = []
    launches = []
    scales = set()
    for i, (guard, row) in enumerate(tensor):
        check_fields("hc_tensor", row, ("width", "decode_rows", "prefill_rows", "tf32_switch_rows",
                                        "tf32_splits", "triplet_splits", "combine_small_rows",
                                        "combine_prefill_range"))
        width = row["width"]
        if not 4096 <= width <= 8192:
            raise ValueError("striped reduction needs four to eight stripes")
        small, large = map(positive, row["tf32_splits"])
        parts = list(map(positive, row["triplet_splits"]))
        if not parts or any(width * 4 % (64 * n) for n in parts):
            raise ValueError("invalid triplet split")
        first, last = map(positive, row["combine_prefill_range"])
        if first > last:
            raise ValueError("empty combine prefill interval")
        args = [width, positive(row["decode_rows"]), positive(row["prefill_rows"]),
                positive(row["tf32_switch_rows"]), small, large,
                positive(row["combine_small_rows"]), first, last]
        lines.append(f"inline constexpr Projection projection_{i}{{{', '.join(map(str, args))}}};")
        if width not in scales:
            scales.add(width)
            scale, = struct.unpack("f", struct.pack("f", 1 / math.sqrt(width)))
            lines.append(f"template<> struct GateScale<{width}> {{ "
                         f"static constexpr float value = {scale.hex()}f; }};")
        lookup.append(f"  if (k == {width * 4} && {guard}) return &projection_{i};")
        valid = " || ".join(f"splits == {n}" for n in parts)
        launches.append(f"  if (width == {width} && {guard}) {{ launch.template operator()<{width}>"
                     f"(projection_{i}, {valid}); return true; }}")
    lines += ["inline const Projection* projection(long long k) {", *lookup, "  return nullptr;", "}",
              "template<class F> inline bool tensor(long long width, F launch, long long splits = 0) {",
              *launches, "  return false;", "}"]
    lines.append("template<class F> inline bool columns(long long width, long long splits, F launch) {")
    for guard, row in columns:
        width = row["width"]
        check_fields("hc_columns", row, ("width", "splits", "column_blocks", "separate_blocks"))
        if not row["splits"]:
            raise ValueError("empty column split list")
        for split in map(positive, row["splits"]):
            if width % (256 * split) or split > 65535:
                raise ValueError("column split must span whole thread blocks")
            lines.append(f"  if (width == {width} && splits == {split} && {guard}) {{ launch.template operator()"
                         f"<{width}, {split}, {positive(row['column_blocks'])}>(); return true; }}")
    lines += ["  return false;", "}"]
    lines.append("inline bool separate(long long width, long long blocks) {")
    for guard, row in columns:
        lines.append(f"  if (width == {row['width']} && {guard}) return blocks <= {positive(row['separate_blocks'])};")
    lines += ["  return false;", "}", "}  // namespace qvac_grid::native_shapes"]
    write(output / "native_shapes.h", "\n".join(lines) + "\n")


def generate_rms(rows, output):
    code = []
    for guard, row in rows:
        check_fields("rms_striped", row, ("width", "threads"))
        width, threads = positive(row["width"]), positive(row["threads"])
        if threads not in (32, 64) or width % (threads * 8) or width > 8192:
            raise ValueError(f"unsupported striped RMS configuration {row}")
        code.append(f"if (width == {width} && {guard}) launch.operator()<{width}, {threads}>(); else\n")
    write(output / "rms.inc", "".join(code))


def generate_mix(variants, output):
    code = []
    for guard, row in variants:
        check_fields("mix4_striped", row, ("width", "splits", "prefetch_splits", "prefetch_rows", "steps"))
        width = positive(row["width"])
        if width % 1024:
            raise ValueError(f"unsupported striped mix4 width {width}")
        rows, steps = positive(row["prefetch_rows"]), positive(row["steps"])
        code.append(f"if (h == {width} && {guard}) {{\n  mix = mix4<false, {width}>;\n")
        for parts in row["splits"]:
            code.append(f"  if (splits == {positive(parts)}) mix = mix4<false, {width}, {parts}>;\n")
        code.append(f"  if (n <= {rows} && steps == {steps} && weight.defined() "
                    "&& aligned8(weight) && aligned8(r)) {\n")
        for parts in row["prefetch_splits"]:
            code.append(f"    if (splits == {positive(parts)}) mix = mix4<false, {width}, {parts}, true>;\n")
        code.append("  }\n}\n")
    write(output / "mix4.inc", "".join(code))


def generate_humming(targets, output):
    plans = {}
    offset = 0
    selectors = {}
    inputs = {}
    kernels = {}
    for device, overrides in targets:
        prefix, sms = device["device_prefix"], device["sms"]
        for directory, profile, ident in overrides:
            if "humming" not in profile:
                continue
            tuning = profile["humming"]
            check_fields("humming", tuning, ("plans", "input_limit"))
            filename = tuning["plans"]
            if "plans" in device and filename not in device["plans"]:
                continue
            limit = positive(tuning["input_limit"])
            for name, plan in read_spec(directory, filename).items():
                check_fields(name, plan, ("n", "k", "pad_n", "pad_k", "bits", "quant_method", "indexed",
                                          "top_k", "experts", "sublayer", "ordered_stream_k",
                                          "configs", "bounds", "quant"))
                plan.update(device_prefix=prefix, sms=sms, input_limit=limit, profile=ident)
                bits, quant = plan["bits"], plan["quant_method"]
                if (positive(bits), quant) not in ((8, "mxfp4"), (16, "mxfp4"), (16, "nvfp4")):
                    raise ValueError(f"{name}: unsupported Humming precision")
                for axis in ("n", "k"):
                    pad = plan.setdefault("pad_" + axis, 0)
                    if type(pad) is not int or not 0 <= pad < positive(plan[axis]):
                        raise ValueError(f"{name}: invalid {axis} padding")
                if type(plan.get("ordered_stream_k", False)) is not bool:
                    raise ValueError(f"{name}: ordered_stream_k must be boolean")
                top_k = positive(plan["top_k"])
                if plan["sublayer"] not in ("w13", "w2") or type(plan["indexed"]) is not bool:
                    raise ValueError(f"{name}: unsupported Humming projection or layout")
                key = (ident, sms, limit, plan["sublayer"], bits, quant, plan["indexed"],
                       positive(plan["experts"]), top_k, plan["n"] - plan["pad_n"],
                       plan["k"] - plan["pad_k"])
                # Runtime matches the device name with starts_with. Reject
                # intersections only for otherwise identical logical plans.
                prefixes = selectors.setdefault(key, set())
                for other in prefixes:
                    if prefix.startswith(other) or other.startswith(prefix):
                        raise ValueError(f"{name}: duplicate Humming selector {key} "
                                         f"with overlapping prefixes {other!r} and {prefix!r}")
                prefixes.add(prefix)
                end = 0
                for lo, hi, override, index in plan["bounds"]:
                    if lo != end or hi <= lo or not 0 <= override <= sms or not 0 <= index < len(plan["configs"]):
                        raise ValueError(f"{name}: invalid Humming interval at {lo}")
                    end = hi
                if not end or bool(plan["quant"]) != (bits == 8):
                    raise ValueError(f"{name}: missing or inconsistent intervals")
                down = plan["sublayer"] == "w2"
                scatter = not down and not plan["indexed"]
                end = 0
                for tile in plan["quant"]:
                    check_fields("input tile", tile, ("lo", "hi", "cols", "threads", "tile", "tokens", "separate"))
                    cols, threads = positive(tile["cols"]), positive(tile["threads"])
                    # Humming's fused input transform uses one token per block
                    # and 128-value groups. Each thread covers a whole vector.
                    if (tile["tile"] is not True or tile["tokens"] != 1 or cols % threads
                            or threads > 1024 or threads % 32 or plan["k"] % 128
                            or 128 % (cols // threads)):
                        raise ValueError(f"{name}: unsupported input tile")
                    if tile["lo"] != end or tile["hi"] <= end or type(tile["separate"]) is not bool:
                        raise ValueError(f"{name}: invalid input interval")
                    end = tile["hi"]
                    args = (top_k if scatter else 0, plan["k"], cols, threads, tile["separate"], down, limit)
                    tile["native_index"] = inputs.setdefault(args, len(inputs))
                # Keep launch indices stable. Only the compiled translation units
                # are shared, never the device or model's scheduling intervals.
                shape = tuple(plan[k] for k in ("n", "k", "bits", "experts", "pad_n", "pad_k",
                                                "quant_method", "indexed"))
                plan["stream_k"] = False
                plan["symbols"] = []
                for i, config in enumerate(plan["configs"]):
                    check_fields("Humming config", config, (
                        "block_shape", "warp_shape", "num_ctas_per_sm", "num_stages", "mma_type",
                        "use_stream_k", "use_tma", "use_tma_a", "use_tma_as", "use_tma_as2", "use_tma_c",
                        "use_warp_spec", "smem_reuse_mode", "wgmma_split_issue_wait", "wgmma_use_late_as",
                        "producer_stage_unroll", "raster_group_m", "use_f16_accum"))
                    for axis in ("block_shape", "warp_shape"):
                        if not isinstance(config[axis], list) or len(config[axis]) != 3:
                            raise ValueError(f"{name}: invalid Humming {axis}")
                        for extent in config[axis]:
                            positive(extent)
                    positive(config["num_ctas_per_sm"])
                    positive(config["num_stages"])
                    for field in ("producer_stage_unroll", "raster_group_m"):
                        positive(config.get(field, 1))
                    for field, value in config.items():
                        if field.startswith(("use_", "wgmma_")) and type(value) is not bool:
                            raise ValueError(f"{name}: {field} must be boolean")
                    if (config["mma_type"] not in ("mma", "wgmma")
                            or config.get("smem_reuse_mode", "none") not in ("none", "all_stages")
                            or any(config.get(k) for k in ("use_f16_accum", "use_tma_as", "use_tma_as2"))):
                        raise ValueError(f"{name}: unsupported Humming configuration")
                    plan["stream_k"] |= config["use_stream_k"]
                    ordered = plan.get("ordered_stream_k", False) and config["use_stream_k"]
                    signature = (shape, ordered, json.dumps(config, sort_keys=True))
                    symbol = kernels.setdefault(signature, f"grid_hum_plan_{len(plans):05}_{i}")
                    plan["symbols"].append(symbol)
                plan["offset"] = offset
                offset += len(plan["configs"])
                plans[f"plan_{len(plans):05}"] = plan

    cases = []
    for args, index in inputs.items():
        parameters = ", ".join(map(json.dumps, args))
        cases.append(f"case {index}: return input_kernel<{parameters}>();\n")
    write(output / "quant.inc", "".join(cases))
    write(output / "plans.json", json.dumps(plans, indent=2) + "\n")
    for plan in plans.values():
        del plan["configs"], plan["symbols"]
    write(output / "tuning.json", json.dumps(plans) + "\n")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
