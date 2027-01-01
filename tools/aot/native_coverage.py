"""Audit a native build without a GPU. Report references, not runtime reachability."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess


# These dispatchers currently reject every runtime-compilation request. The
# linked fallback may only be reached for a particular flag, shape or dtype.
REJECTED = {"launch_triton", "prepare_triton", "cute_dsl_function", "prepare_cute_dsl",
            "tilelang_cubin", "inductor_operation"}


def audit(runtime, packages, root):
    objects = defaultdict(set)
    symbols = set()
    nm = subprocess.check_output(["nm", "-A", "-C", "-g", str(runtime)], text=True)
    for line in nm.splitlines():
        if match := re.search(r":([^:]+)\.o:\s+U qvac_grid::PackageKernels::(\w+)\(", line):
            if match[2] in REJECTED:
                objects[match[1]].add(match[2])
        if match := re.search(r" T (qvac_grid_call_\w+)$", line):
            symbols.add(match[1])
    callers = []
    wrappers = []
    rejections = []
    for path in sorted((root / "src").rglob("*.cpp")):
        source = path.read_text()
        relative = str(path.relative_to(root))
        methods = objects.get(path.name, set())
        for line, text in enumerate(source.splitlines(), 1):
            if any(reason in text for reason in ("requires a runtime-compiled module",
                                                  "has no native implementation",
                                                  "Native CUDA implementation missing")):
                rejections.append(dict(source=relative, line=line, text=text.strip()))
            # Some wrappers pass the operator through a variable to launch_triton.
            if "launch_triton" in methods and (match := re.search(r'\blaunch\(\s*"([\w.]+)"', text)):
                wrappers.append(dict(source=relative, line=line, argument=match[1]))
        if not methods:
            continue
        for match in re.finditer(r'(?:\.|->)(' + '|'.join(sorted(methods)) +
                                 r')\(\s*("[^"]+"|[^,\n]+)', source):
            callers.append(dict(source=relative, line=source.count("\n", 0, match.start()) + 1,
                                dispatch=match[1], argument=match[2]))
    # A linked symbol alone does not establish support. Check the operation
    # and its per-entry bindings in the native dispatcher as well.
    spec = json.loads((root / "kernels/specs" / packages.name / "flashinfer.json").read_text())
    bindings = {op: {"qvac_grid_call_" + name: "qvac_grid_call_" + symbol
                     for name, symbol in entries.items()} for op, entries in spec.items()}
    unlinked = sorted({entry for names in bindings.values() for entry in names.values()} - symbols)
    if unlinked:
        raise ValueError(f"unlinked native FlashInfer symbols: {unlinked}")
    absent = defaultdict(list)
    checked = 0
    for manifest in sorted(packages.glob("*/manifest.json")):
        data = json.loads(manifest.read_text())
        if data.get("format_version") != 5:
            raise ValueError(f"{manifest} is not a native package")
        for recipe in data.get("flashinfer_modules", []):
            operation = recipe["operation"]
            for entry in recipe["entrypoints"]:
                checked += 1
                if bindings.get(operation, {}).get(entry) not in symbols:
                    absent[operation + "." + entry.removeprefix("qvac_grid_call_")].append(manifest.parent.name)
    if not checked or not symbols:
        raise ValueError("no native FlashInfer entries or library symbols found")
    return dict(flashinfer_entries_checked=checked, missing_flashinfer_bindings=dict(sorted(absent.items())),
                rejecting_dispatchers_by_object={k: sorted(v) for k, v in sorted(objects.items())},
                potential_call_sites=callers, potential_wrapped_launches=wrappers,
                explicit_rejections=rejections)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("packages", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = audit(args.runtime, args.packages, Path(__file__).resolve().parents[2])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))
    required = {"trtllm_comm.trtllm_lamport_initialize", "trtllm_comm.trtllm_allreduce_fusion"}
    failures = [key for key in report["missing_flashinfer_bindings"]
                if key in required or key.startswith(("sampling.", "topk.", "batch_mla_bf16_e4m3_nope_hd512.",
                                                      "batch_prefill_bf16_bf16_hd256.", "batch_prefill_bf16_bf16_hd256_fa3.",
                                                      "cascade.", "quantization."))]
    if failures:
        raise SystemExit(f"missing required native bindings: {failures}")
