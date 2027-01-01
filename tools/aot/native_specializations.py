"""Generate native launch cases and plan metadata at configure time."""
from functools import lru_cache
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def write(path, content):
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


def positive(value):
    if type(value) is not int or not 0 < value <= 2147483647:
        raise ValueError(f"expected a positive signed 32-bit integer, got {value!r}")
    return value


def generate(root, output, cxx="c++", *selected):
    spec = json.loads((root / "native.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    names = selected or spec["profiles"]
    if not names or len(set(names)) != len(names) or any(
            Path(name).name != name or name not in spec["profiles"] for name in names):
        raise ValueError(f"expected distinct profiles from native.json, got {names!r}")
    profiles = [json.loads((root / path).read_text()) for path in names]

    def rows(key):
        result = []
        for profile in profiles:
            entries = profile.get(key, [])
            for row in entries if isinstance(entries, list) else [entries]:
                if not isinstance(row, dict):
                    raise ValueError(f"{key} must contain objects")
                if row not in result:
                    result.append(row)
        return result

    generate_shapes(spec, rows, output)
    generate_rms(rows("rms_striped"), output)
    generate_mix(rows("mix4_striped"), output)
    devices = spec.get("devices", spec.get("humming", []))
    generate_humming(devices, profiles, root, output)
    generate_deep_gemm(devices, profiles, rows, root, output, cxx)


@lru_cache(maxsize=None)
def build_enumerator(cxx):
    # Keep one host tool for all profiles generated in this process.
    project = Path(__file__).resolve().parents[2]
    tmp = tempfile.TemporaryDirectory()
    subprocess.run([cxx, "-std=c++20", "-I", project / "include",
                    project / "tools/aot/native_deep_gemm.cpp",
                    project / "src/kernels/deep_gemm_sm90.cpp",
                    "-o", Path(tmp.name) / "enumerate"], check=True)
    return tmp


def generate_deep_gemm(devices, profiles, rows, root, output, cxx):
    families = {}
    requests = set()
    schedules = set()

    def add(family, *args):
        families.setdefault(family, set()).add(tuple(map(str, args)))

    tensor, columns = rows("hc_tensor"), rows("hc_columns")
    if (tensor or columns) and not devices:
        raise ValueError("DeepGEMM prenorm requires target devices")
    for device in devices:
        sms = positive(device["sms"])
        for row in tensor:
            for split in row["tf32_splits"]:
                if split > row["width"] * 4 // 64:
                    raise ValueError("invalid TF32 projection split")
                requests.add(("prenorm", sms, split, 4 * row["width"]))
        for row in columns:
            requests.add(("prenorm", sms, 0, 4 * row["width"]))

    for profile in profiles:
        if "deep_gemm" not in profile:
            continue
        recipe = json.loads((root / profile["deep_gemm"]).read_text())
        if not devices or not recipe or recipe.keys() - {"mqa", "fp8_block32"}:
            raise ValueError("DeepGEMM requires target devices and a supported recipe")
        for device in devices:
            sms = positive(device["sms"])
            for shape in recipe.get("fp8_block32", []):
                n, k = positive(shape["n"]), positive(shape["k"])
                if n % 8 or k % 32 or sms % 2:
                    raise ValueError("invalid SM90 block-32 GEMM dimensions or SM count")
                requests.add(("fp8", sms, n, k))
            if "mqa" in recipe:
                mqa = recipe["mqa"]
                exact = positive(mqa["exact_schedule_rows"])
                if exact % 32 or not mqa["heads"]:
                    raise ValueError("invalid SM90 MQA schedule interval or head list")
                requests.add(("schedule", sms, exact, 0))
                for heads in mqa["heads"]:
                    if positive(heads) not in (32, 64):
                        raise ValueError("unsupported SM90 MQA head count")
                    for compressed, clean in (("false", "true"), ("false", "false"), ("true", "false")):
                        add("sm90_fp8_mqa_logits", heads, 128, compressed, clean,
                            128 // heads, 256, 3, 3, sms, 128, 512, "float")
                    for queries in (1, 2):
                        for dtype in ("float", "cutlass::bfloat16_t"):
                            add("sm90_fp8_paged_mqa_logits", queries, heads, 128, 64,
                                "true", "false", 3, 3, 256, 128, 512, dtype)

    if requests:
        tool = Path(build_enumerator(cxx).name) / "enumerate"
        data = "".join(" ".join(map(str, request)) + "\n" for request in sorted(requests))
        result = subprocess.run([tool], input=data, text=True, stdout=subprocess.PIPE, check=True)
        for line in result.stdout.splitlines():
            family, *args = line.split()
            add(family, *args)
            if family == "sched::sm90_paged_mqa_logits_metadata":
                schedules.add(int(args[0]))
    # The kernel masks unused rows and receives the real batch as an argument.
    # The selected capacity also determines the launch's shared memory size.
    selector = ["#pragma once", "namespace qvac_grid::native_shapes {",
                "inline constexpr int mqa_capacity(long long rows) {"]
    for count in sorted(schedules):
        selector.append(f"  if (rows <= {count}) return {count};")
    selector.extend(["  return 0;", "}", "}"])
    write(output / "native_mqa.h", "\n".join(selector) + "\n")
    write(output / "deep_gemm.json", json.dumps({k: sorted(v) for k, v in families.items()},
                                                sort_keys=True) + "\n")


def generate_shapes(spec, rows, output):
    lines = ["#pragma once", "namespace qvac_grid::native_shapes {"]

    # Emit exact matches before a shape's optional wildcard. Equal entries
    # shared by profiles were coalesced by rows(). Never use profile order
    # to resolve conflicting policies.
    def selector(family, keys, fields, optional=None):
        name = "".join(word.title() for word in family.split("_"))
        args = ", ".join("long long " + k for k in keys)
        lines.append(f"struct {name} {{ int {', '.join(fields)}; }};")
        cases = {}
        for row in rows(family):
            key = tuple(positive(row[k]) if k != optional or k in row else None for k in keys)
            if key in cases:
                raise ValueError(f"duplicate {family} selector {key}")
            cases[key] = ", ".join(str(positive(row[k])) for k in fields)
        body = []
        fallback = "nullptr"
        for i, (key, values) in enumerate(sorted(cases.items(), key=lambda item: None in item[0])):
            test = " && ".join(f"{k} == {v}" for k, v in zip(keys, key) if v is not None)
            lines.append(f"inline constexpr {name} {family}_{i}{{{values}}};")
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

    for r in rows("gdn"):
        if r["head_dim"] != 128 or r["min_value_heads"] < 17:
            raise ValueError("incompatible gdn SM90 prefill tile")
    selector("gdn", ["head_dim", "key_heads"], ["min_value_heads", "max_prefill_chunk"], "key_heads")
    for r in rows("kda"):
        if r["head_dim"] not in (64, 128, 256) or r["chunk_tokens"] not in (16, 32, 64):
            raise ValueError("unsupported KDA head or chunk tile")
        if r["min_packed_tokens"] > r["max_tokens"]:
            raise ValueError("empty KDA interval")
    selector("kda", ["head_dim", "heads"], ["chunk_tokens", "min_packed_tokens", "max_tokens",
             "graph_max_seqs"], "heads")
    dispatch("kda", ["head_dim"])
    dispatch("kda_chunk", ["chunk_tokens"], "kda")
    for r in rows("indexer"):
        if r["head_dim"] != 128 or r["heads"] % 16 or r["heads"] > 128:
            raise ValueError("unsupported index score tile")
    selector("indexer", ["heads", "head_dim"], ["tensor_min_columns"])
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
    for r in rows("pool"):
        if (r["head_dim"], r["page_tokens"]) != (128, 64) or (
                "pool_size" in r and 64 % positive(r["pool_size"])):
            raise ValueError("unsupported pooled attention tile")
        if r["ordered_pools"] != 512 or r["ordered_max_columns"] > 1 << 20:
            raise ValueError("unsupported ordered top-k capacity")
    selector("pool", ["pool_size"], ["head_dim", "page_tokens", "ordered_pools",
             "ordered_max_columns"], "pool_size")
    intervals = []
    for r in rows("shifted_rms"):
        lo, hi = positive(r["min_exclusive"]), positive(r["max_width"])
        if lo >= hi or hi > 64 * 8 * 12:
            raise ValueError("unsupported shifted RMS interval")
        intervals.append(f"(width > {lo} && width <= {hi})")
    lines.append("inline constexpr bool shifted_rms(long long width) { return width % 8 == 0 && (" +
                 (" || ".join(intervals) or "false") + "); }")

    selector("ordered_mla", ["heads", "latent_dim", "width"], ["rows"])
    for r in rows("ordered_bf16"):
        # Existing profiles keep the original single-vector GEMV.
        first = positive(r.setdefault("min_input_rows", 2))
        if first >= positive(r["min_rows"]):
            raise ValueError("empty ordered BF16 padding interval")
    selector("ordered_bf16", ["input_width", "output_width"], ["min_input_rows", "min_rows"])
    for r in rows("routing"):
        if (r["min_slots"] < 33 or not r["min_slots"] <= r["wide_slots"] <= r["slots"] <= 4096
                or r["wide_slots"] > 2048 or r["experts"] > 64
                or not r["experts"] <= r["wide_experts"] <= 256):
            raise ValueError("invalid route permutation capacity")
    selector("routing", ["top_k", "local_experts"],
             ["min_slots", "slots", "experts", "wide_slots", "wide_experts"], "local_experts")
    for r in rows("mhc"):
        if (not r["ffn_rows"] <= r["fused_rows"] <= 32 or r["switch_rows"] > r["fused_rows"] + 1
                or any(r[k] not in (4, 8) for k in ("small_splits", "splits"))):
            raise ValueError("unsupported fused mHC policy")
    for r in rows("mhc_prenorm"):
        if not any(c["width"] == r["width"] and r["splits"] in c["splits"] for c in rows("hc_columns")):
            raise ValueError("fixed mHC prenorm requires a matching column split")
    selector("mhc_prenorm", ["width"], ["splits"])
    selector("mhc", ["width"], ["ffn_rows", "fused_rows", "switch_rows", "small_splits", "splits",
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


def generate_humming(devices, profiles, root, output):
    plans = {}
    offset = 0
    selectors = {}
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
