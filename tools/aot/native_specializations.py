"""Generate native launch cases and plan metadata at configure time."""
import json
from pathlib import Path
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
    generate_rms(spec["rms_striped"], output)
    generate_mix(spec["mix4_striped"], output)
    generate_humming(spec["humming"], root, output)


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


def generate_humming(devices, root, output):
    plans = {}
    offset = 0
    selectors = set()
    inputs = {}
    for device in devices:
        prefix, sms = device["device_prefix"], positive(device["sms"])
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("missing Humming device prefix")
        for filename in device["plans"]:
            for name, plan in json.loads((root / filename).read_text()).items():
                plan.update(device_prefix=prefix, sms=sms)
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
                key = (prefix, sms, plan["sublayer"], bits, quant, plan["indexed"],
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
                    args = (top_k if scatter else 0, plan["k"], cols, threads, tile["separate"], down)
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
