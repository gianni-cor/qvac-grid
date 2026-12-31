"""Generate native launch cases and plan metadata at configure time."""
import json
import math
from pathlib import Path
import struct
import sys


def write(path, content):
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"expected a positive integer, got {value!r}")
    return value


def generate(root, output):
    spec = json.loads((root / "native.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    profiles = [json.loads((root / path).read_text()) for path in spec["profiles"]]

    def rows(key):
        return [row for profile in profiles for row in profile.get(key, [])]

    generate_shapes(profiles, rows("hc_tensor"), rows("hc_columns"), output)
    generate_rms(rows("rms_striped"), output)
    generate_mix(rows("mix4_striped"), output)
    generate_humming(spec["humming"], profiles, root, output)

    families = {}
    for profile in profiles:
        if "deep_gemm" not in profile:
            continue
        for family, variants in json.loads((root / profile["deep_gemm"]).read_text()).items():
            merged = families.setdefault(family, [])
            for variant in variants:
                if variant not in merged:
                    merged.append(variant)
    write(output / "deep_gemm.json", json.dumps(families) + "\n")


def generate_shapes(profiles, tensor, columns, output):
    # These layouts have one implementation each. Refuse incompatible requests
    # until a kernel implementing that layout is registered.
    def layout(key):
        variants = [profile[key] for profile in profiles if key in profile]
        if not variants or any(v != variants[0] for v in variants):
            raise ValueError(f"missing or incompatible {key} layouts")
        return variants[0]

    lines = ["#pragma once", "namespace qvac_grid::native_shapes {"]
    for family, keys in (("gdn", ["head_dim"]), ("indexer", ["heads", "head_dim"]),
                         ("kda", ["head_dim", "chunk_tokens", "min_packed_tokens", "max_tokens"]),
                         ("pool", ["head_dim", "page_tokens"]),
                         ("kv_page", ["head_dim", "rotary_dim", "scale_group"]),
                         ("shifted_rms", ["min_exclusive", "max_width"])):
        settings = layout(family)
        for key in keys:
            lines.append(f"inline constexpr int {family}_{key} = {positive(settings[key])};")

    if layout("shifted_rms")["min_exclusive"] >= layout("shifted_rms")["max_width"]:
        raise ValueError("empty shifted RMS interval")
    if layout("kda")["min_packed_tokens"] > layout("kda")["max_tokens"]:
        raise ValueError("empty KDA interval")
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


def generate_humming(devices, profiles, root, output):
    plans = {}
    offset = 0
    selectors = set()
    inputs = {}
    for device in devices:
        prefix, sms = device["device_prefix"], positive(device["sms"])
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("missing Humming device prefix")
        for profile in profiles:
            if "humming" not in profile:
                continue
            tuning = profile["humming"]
            filename = tuning["plans"]
            if "plans" in device and filename not in device["plans"]:
                continue
            limit = positive(tuning["input_limit"])
            for name, plan in json.loads((root / filename).read_text()).items():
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
                key = (prefix, sms, limit, plan["sublayer"], bits, quant, plan["indexed"],
                       positive(plan["experts"]), top_k, plan["n"] - plan["pad_n"],
                       plan["k"] - plan["pad_k"])
                if key in selectors:
                    raise ValueError(f"{name}: duplicate Humming selector {key}")
                selectors.add(key)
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
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
