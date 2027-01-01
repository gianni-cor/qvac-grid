"""SM90 tile limits and DeepGEMM instantiation for the Hopper backend."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

from native_codegen import check_fields, positive, read_spec, write


def validate(rows):
    for r in rows("mix4_striped"):
        # mix4 stages four residuals and a weight row in BF16, the
        # 25-column split tile, squares and reduction scratch in FP32.
        for prefetch, key in ((False, "splits"), (True, "prefetch_splits")):
            for parts in r[key]:
                staged = 10 * positive(r["width"]) if prefetch else 16
                shared = staged + 4 * (25 * positive(parts) + 1024 + 24 + 4 + 8)
                if shared > 232448:
                    raise ValueError(f"mix4_striped exceeds SM90 shared memory: {shared} bytes")
    for r in rows("gdn"):
        if r["head_dim"] != 128 or r["min_value_heads"] < 17:
            raise ValueError("incompatible gdn SM90 prefill tile")
    for r in rows("kda"):
        if r["head_dim"] not in (64, 128, 256) or r["chunk_tokens"] not in (16, 32, 64):
            raise ValueError("unsupported KDA head or chunk tile")
        if r["min_packed_tokens"] > r["max_tokens"]:
            raise ValueError("empty KDA interval")
    for r in rows("indexer"):
        if r["head_dim"] != 128 or r["heads"] % 16 or r["heads"] > 128:
            raise ValueError("unsupported index score tile")
    for r in rows("pool"):
        if (r["head_dim"], r["page_tokens"]) != (128, 64) or (
                "pool_size" in r and 64 % positive(r["pool_size"])):
            raise ValueError("unsupported pooled attention tile")
        if r["ordered_pools"] != 512 or r["ordered_max_columns"] > 1 << 20:
            raise ValueError("unsupported ordered top-k capacity")
    for r in rows("routing"):
        if (r["min_slots"] < 33 or not r["min_slots"] <= r["wide_slots"] <= r["slots"] <= 4096
                or r["wide_slots"] > 2048 or r["experts"] > 64
                or not r["experts"] <= r["wide_experts"] <= 256):
            raise ValueError("invalid route permutation capacity")


@lru_cache(maxsize=None)
def build_enumerator(cxx):
    # Keep one host tool for all profiles generated in this process.
    directory = Path(__file__).resolve().parent
    project = directory.parents[2]
    tmp = tempfile.TemporaryDirectory()
    subprocess.run([cxx, "-std=c++20", "-I", project / "include",
                    directory / "deep_gemm.cpp",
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
        for row in rows("mhc_prenorm"):
            requests.add(("prenorm", sms, positive(row["splits"]), 4 * row["width"]))
        for row in columns:
            requests.add(("prenorm", sms, 0, 4 * row["width"]))

    for profile in profiles:
        if "deep_gemm" not in profile:
            continue
        recipe = read_spec(root, profile["deep_gemm"])
        if not devices or not recipe or recipe.keys() - {"mqa", "fp8_block32"}:
            raise ValueError("DeepGEMM requires target devices and a supported recipe")
        for device in devices:
            sms = positive(device["sms"])
            for shape in recipe.get("fp8_block32", []):
                check_fields("fp8_block32", shape, ("n", "k"))
                n, k = positive(shape["n"]), positive(shape["k"])
                if n % 8 or k % 32 or sms % 2:
                    raise ValueError("invalid SM90 block-32 GEMM dimensions or SM count")
                requests.add(("fp8", sms, n, k))
            if "mqa" in recipe:
                mqa = recipe["mqa"]
                check_fields("mqa", mqa, ("heads", "exact_schedule_rows"))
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
