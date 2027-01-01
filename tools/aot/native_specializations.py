"""Generate native launch cases and plan metadata at configure time."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import re
import struct
import sys

from native_codegen import positive, read_spec, write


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
# and template arguments belong to the architecture's model profiles.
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
}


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
            overrides[path.name] = (directory, override, profiles[path.name])

    # Iterate in profile order so a filtered build keeps its usual launch indices.
    for name in profiles:
        if name in overrides:
            yield overrides[name]


def generate(root, output, cxx="c++", *selected):
    spec = read_spec(root, "native.json")
    backend = load_backend(spec["target"])
    output.mkdir(parents=True, exist_ok=True)
    names = selected or spec["profiles"]
    if not names or len(set(names)) != len(names) or any(
            Path(name).name != name or name not in spec["profiles"] for name in names):
        raise ValueError(f"expected distinct profiles from native.json, got {names!r}")
    models = root / "models"
    profiles = {name: read_spec(models, name) for name in names}
    for name, profile in profiles.items():
        if "humming" in profile:
            raise ValueError(f"{name}: Humming plans belong in a device override")
    rows = collect(profiles.values())
    devices = spec.get("devices", [])
    targets = [(d, list(device_profiles(root, d, profiles, spec["profiles"]))) for d in devices]
    tuning = device_tuning(targets)
    generate_shapes(spec, rows, output, tuning, backend)
    generate_rms(rows("rms_striped"), output)
    generate_mix(rows("mix4_striped"), output)
    generate_humming(targets, output)
    backend.generate_deep_gemm(devices, profiles.values(), rows, models, output, cxx)


def device_tuning(targets):
    """Match partial overrides against their own model before merging registries."""
    tuning = []
    for device, overrides in targets:
        changes = {}
        for directory, override, model in overrides:
            for family, keys in SELECTORS.items():
                for patch in entries(override, family):
                    key = tuple(patch.get(k) for k in keys)
                    base = next((r for r in entries(model, family)
                                 if tuple(r.get(k) for k in keys) == key), None)
                    if base is None or any(k in patch and type(patch[k]) is not int for k in keys):
                        raise ValueError(f"{directory}: unknown {family} selector {key}")
                    policies = changes.setdefault(family, {})
                    if key in policies:
                        raise ValueError(f"duplicate device {family} selector {key}")
                    policies[key] = base | patch
        if not changes:
            continue
        prefix, sms = device["device_prefix"], device["sms"]
        for other, count, _ in tuning:
            if sms == count and (other.startswith(prefix) or prefix.startswith(other)):
                raise ValueError(f"overlapping prefixes for device tuning: {prefix!r}, {other!r}")
        tuning.append((prefix, sms, changes))
    return tuning


def generate_shapes(spec, base_rows, output, tuning, backend):
    def rows(family):
        return base_rows(family) + [row for _, _, changes in tuning
                                   for row in changes.get(family, {}).values()]

    backend.validate(rows)
    lines = ["#pragma once", "namespace qvac_grid::native_shapes {"]

    if tuning:
        lines[1:1] = ["#include <string_view>", "#include <type_traits>"]
        lines += ["#define QVAC_GRID_NATIVE_DEVICE_TUNING 1",
                  "int current_device_policy();",
                  "inline constexpr int device_policy(std::string_view name, int sms) {"]
        for index, (prefix, sms, _) in enumerate(tuning, 1):
            lines.append(f"  if (sms == {sms} && name.starts_with({json.dumps(prefix)})) return {index};")
        lines += ["  return 0;", "}"]

    # Emit exact matches before a shape's optional wildcard. Equal entries
    # shared by profiles were coalesced by rows(). Never use profile order
    # to resolve conflicting policies.
    def selector(family, fields, optional=None):
        keys = SELECTORS[family]
        name = "".join(word.title() for word in family.split("_"))
        args = ", ".join("long long " + k for k in keys)
        lines.append(f"struct {name} {{ int {', '.join(fields)}; }};")
        cases = {}
        for row in base_rows(family):
            key = tuple(positive(row[k]) if k != optional or k in row else None for k in keys)
            if key in cases:
                raise ValueError(f"duplicate {family} selector {key}")
            cases[key] = ", ".join(str(positive(row[k])) for k in fields)
        body = []
        fallback = "nullptr"
        for i, (key, values) in enumerate(sorted(cases.items(), key=lambda item: None in item[0])):
            test = " && ".join(f"{k} == {v}" for k, v in zip(keys, key) if v is not None)
            lines.append(f"inline constexpr {name} {family}_{i}{{{values}}};")
            for index, (_, _, changes) in enumerate(tuning, 1):
                override = changes.get(family, {}).get(key)
                if override is None:
                    continue
                unknown = override.keys() - set(keys) - set(fields)
                if unknown:
                    raise ValueError(f"unknown {family} fields {sorted(unknown)}")
                args_override = ", ".join(str(positive(override[k])) for k in fields)
                label = f"{family}_{i}_device_{index}"
                lines.append(f"inline constexpr {name} {label}{{{args_override}}};")
                condition = f"{test} && " if test else ""
                body.append(f"  if ({condition}!std::is_constant_evaluated() && "
                            f"current_device_policy() == {index}) return &{label};")
            if test:
                body.append(f"  if ({test}) return &{family}_{i};")
            else:
                fallback = f"&{family}_{i}"
        body.append(f"  return {fallback};")
        lines.extend([f"inline constexpr const {name}* {family}({args}) {{", *body, "}"])

    def dispatch(family, keys, source=None):
        args = ", ".join("long long " + k for k in keys)
        lines.append(f"template<class F> inline bool dispatch_{family}({args}, F launch) {{")
        variants = dict.fromkeys(tuple(positive(row[k]) for k in keys) for row in rows(source or family))
        for key in variants:
            test = " && ".join(f"{k} == {v}" for k, v in zip(keys, key))
            params = ", ".join(map(str, key))
            lines.append(f"  if ({test}) {{ launch.template operator()<{params}>(); return true; }}")
        lines.extend(["  return false;", "}"])

    selector("gdn", ["min_value_heads", "max_prefill_chunk"], "key_heads")
    selector("kda", ["chunk_tokens", "min_packed_tokens", "max_tokens",
             "graph_max_seqs"], "heads")
    dispatch("kda", ["head_dim"])
    dispatch("kda_chunk", ["chunk_tokens"], "kda")
    selector("indexer", ["tensor_min_columns"])
    dispatch("indexer", ["heads", "head_dim"])
    dims = sorted({row["head_dim"] for row in rows("indexer")})
    supported = " || ".join(f"dim == {dim}" for dim in dims) or "false"
    lines.append(f"inline constexpr bool index_dim(long long dim) {{ return {supported}; }}")
    for r in rows("kv_page"):
        cols = positive(r["head_dim"]) - positive(r["rotary_dim"])
        if cols <= 0 or cols % positive(r["scale_group"]) or cols % 2:
            raise ValueError("invalid KV page layout")
        if r["head_dim"] + r["rotary_dim"] + cols // r["scale_group"] + 7 > 2147483647:
            raise ValueError("KV row byte count exceeds signed 32-bit indexing")
    dispatch("kv_page", ["head_dim", "rotary_dim", "scale_group"])
    selector("pool", ["head_dim", "page_tokens", "ordered_pools",
             "ordered_max_columns"], "pool_size")
    intervals = []
    for r in rows("shifted_rms"):
        lo, hi = positive(r["min_exclusive"]), positive(r["max_width"])
        if lo >= hi or hi > 64 * 8 * 12:
            raise ValueError("unsupported shifted RMS interval")
        intervals.append(f"(width > {lo} && width <= {hi})")
    lines.append("inline constexpr bool shifted_rms(long long width) { return width % 8 == 0 && (" +
                 (" || ".join(intervals) or "false") + "); }")

    selector("ordered_mla", ["rows"])
    for r in rows("ordered_bf16"):
        # Existing profiles keep the original single-vector GEMV.
        first = positive(r.setdefault("min_input_rows", 2))
        if first >= positive(r["min_rows"]):
            raise ValueError("empty ordered BF16 padding interval")
    selector("ordered_bf16", ["min_input_rows", "min_rows"])
    selector("routing", ["min_slots", "slots", "experts", "wide_slots", "wide_experts"], "local_experts")
    for r in rows("mhc"):
        if (not r["ffn_rows"] <= r["fused_rows"] <= 32 or r["switch_rows"] > r["fused_rows"] + 1
                or any(r[k] not in (4, 8) for k in ("small_splits", "splits"))):
            raise ValueError("unsupported fused mHC policy")
    for r in rows("mhc_prenorm"):
        if not any(c["width"] == r["width"] and r["splits"] in c["splits"] for c in rows("hc_columns")):
            raise ValueError("fixed mHC prenorm requires a matching column split")
    selector("mhc_prenorm", ["splits"])
    selector("mhc", ["ffn_rows", "fused_rows", "switch_rows", "small_splits", "splits",
                                 "post_rows", "vector_min_rows"])
    for key in ("mhc_vector_min_rows", "marlin_min_k", "marlin_max_n_exclusive", "marlin_min_slices"):
        lines.append(f"inline constexpr int {key} = {positive(spec[key])};")
    widths = list(map(positive, spec["norm_thread_boundaries"]))
    if len(widths) != 3 or widths != sorted(set(widths)):
        raise ValueError("invalid normalization thread boundaries")
    lines.append("inline constexpr int norm_threads(int width) { return " +
                 "".join(f"width <= {w} ? {t} : " for w, t in zip(widths, (32, 64, 128))) + "256; }")

    tensor, columns = rows("hc_tensor"), rows("hc_columns")
    seen = set()
    for row in tensor + columns:
        width = positive(row["width"])
        if width in seen or width % 1024:
            raise ValueError(f"duplicate or unsupported projection width {width}")
        seen.add(width)

    lines += ["struct Projection {",
              "  int width, decode_rows, prefill_rows, tf32_switch_rows, small_splits, large_splits;",
              "  int combine_small_rows, combine_first, combine_last;",
              "  constexpr int decode_splits() const { return width * 4 / 256; }",
              "};"]
    lines.append("template<int Width> struct GateScale;")
    lookup = []
    cases = []
    for row in tensor:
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
        lines.append(f"inline constexpr Projection projection_{width}{{{', '.join(map(str, args))}}};")
        scale, = struct.unpack("f", struct.pack("f", 1 / math.sqrt(width)))
        lines.append(f"template<> struct GateScale<{width}> {{ "
                     f"static constexpr float value = {scale.hex()}f; }};")
        lookup.append(f"  if (k == {width * 4}) return &projection_{width};")
        valid = " || ".join(f"splits == {n}" for n in parts)
        cases.append(f"  if (width == {width}) {{ launch.template operator()<{width}>"
                     f"(projection_{width}, {valid}); return true; }}")
    lines += ["inline const Projection* projection(long long k) {", *lookup, "  return nullptr;", "}",
              "template<class F> inline bool tensor(long long width, F launch, long long splits = 0) {",
              *cases, "  return false;", "}"]
    lines.append("template<class F> inline bool columns(long long width, long long splits, F launch) {")
    for row in columns:
        width = row["width"]
        for split in map(positive, row["splits"]):
            if width % (256 * split):
                raise ValueError("column split must span whole thread blocks")
            lines.append(f"  if (width == {width} && splits == {split}) {{ launch.template operator()"
                         f"<{width}, {split}, {positive(row['column_blocks'])}>(); return true; }}")
    lines += ["  return false;", "}"]
    lines.append("inline bool separate(long long width, long long blocks) {")
    for row in columns:
        lines.append(f"  if (width == {row['width']}) return blocks <= {positive(row['separate_blocks'])};")
    lines += ["  return false;", "}", "}  // namespace qvac_grid::native_shapes"]
    write(output / "native_shapes.h", "\n".join(lines) + "\n")


def generate_rms(rows, output):
    rms = {}
    for row in rows:
        width, threads = positive(row["width"]), positive(row["threads"])
        if width in rms or threads not in (32, 64) or width % (threads * 8) or width > 8192:
            raise ValueError(f"duplicate or unsupported striped RMS configuration {row}")
        rms[width] = threads
    write(output / "rms.inc", "".join(
        f"case {width}: launch.operator()<{width}, {threads}>(); break;\n"
        for width, threads in rms.items()))


def generate_mix(variants, output):
    mix = {}
    for row in variants:
        width = positive(row["width"])
        if width in mix or width % 1024:
            raise ValueError(f"duplicate or unsupported striped mix4 width {width}")
        rows, steps = positive(row["prefetch_rows"]), positive(row["steps"])
        code = [f"case {width}:\n", f"  mix = mix4<false, {width}>;\n"]
        for parts in row["splits"]:
            code.append(f"  if (splits == {positive(parts)}) mix = mix4<false, {width}, {parts}>;\n")
        code.append(f"  if (n <= {rows} && steps == {steps} && weight.defined() "
                    "&& aligned8(weight) && aligned8(r)) {\n")
        for parts in row["prefetch_splits"]:
            code.append(f"    if (splits == {positive(parts)}) mix = mix4<false, {width}, {parts}, true>;\n")
        code.append("  }\n  break;\n")
        mix[width] = "".join(code)
    write(output / "mix4.inc", "".join(mix.values()))


def generate_humming(targets, output):
    plans = {}
    offset = 0
    selectors = {}
    inputs = {}
    for device, overrides in targets:
        prefix, sms = device["device_prefix"], device["sms"]
        for directory, profile, _ in overrides:
            if "humming" not in profile:
                continue
            tuning = profile["humming"]
            filename = tuning["plans"]
            if "plans" in device and filename not in device["plans"]:
                continue
            limit = positive(tuning["input_limit"])
            for name, plan in read_spec(directory, filename).items():
                plan.update(device_prefix=prefix, sms=sms, input_limit=limit)
                bits, quant = plan["bits"], plan["quant_method"]
                if (bits, quant) not in ((8, "mxfp4"), (16, "mxfp4"), (16, "nvfp4")):
                    raise ValueError(f"{name}: unsupported Humming precision")
                for axis in ("n", "k"):
                    pad = plan.setdefault("pad_" + axis, 0)
                    if type(pad) is not int or not 0 <= pad < positive(plan[axis]):
                        raise ValueError(f"{name}: invalid {axis} padding")
                top_k = positive(plan["top_k"])
                if plan["sublayer"] not in ("w13", "w2") or type(plan["indexed"]) is not bool:
                    raise ValueError(f"{name}: unsupported Humming projection or layout")
                key = (sms, limit, plan["sublayer"], bits, quant, plan["indexed"],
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
                    cols, threads = positive(tile["cols"]), positive(tile["threads"])
                    if not tile["tile"] or tile["tokens"] != 1 or cols % threads:
                        raise ValueError(f"{name}: unsupported input tile")
                    if tile["lo"] != end or tile["hi"] <= end or type(tile["separate"]) is not bool:
                        raise ValueError(f"{name}: invalid input interval")
                    end = tile["hi"]
                    args = (top_k if scatter else 0, plan["k"], cols, threads, tile["separate"], down, limit)
                    tile["native_index"] = inputs.setdefault(args, len(inputs))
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
        del plan["configs"]
    write(output / "tuning.json", json.dumps(plans) + "\n")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
