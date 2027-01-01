#!/usr/bin/env python3
"""Regenerate the production SGLang subset from a local checkout of the pin.

Read upstream blobs without importing SGLang. No network, compiler or GPU is
needed. The destination must be new so a refresh cannot leave obsolete files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import extract_python_kernels as kernels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from sglang_commit import SGLANG_COMMIT

SPECS = ROOT / "kernels/specs"
VENDOR = ROOT / "third_party/sglang"
PY = Path("python/sglang")
K = PY / "kernels"
AOT = K / "aot"
JIT = K / "jit"
# RMSNorm and Gemma RMSNorm come from FlashInfer's norm.cu.
COMMON = (
    "common_extension.cc",
    "elementwise/activation.cu", "elementwise/topk.cu",
    "gemm/per_token_group_quant_8bit.cu", "kvcacheio/transfer.cu",
    "mamba/causal_conv1d.cu", "moe/fp8_blockwise_moe_kernel.cu",
    "moe/moe_align_kernel.cu", "moe/moe_sum_reduce.cu",
    "moe/moe_topk_softmax_kernels.cu", "moe/prepare_moe_input.cu",
)
# MHAOps resolves these by concatenating layout suffixes in host_pool_transfer.cpp.
MHA = {"transfer_kv_per_layer" + s for s in ("", "_pf_lf", "_ph_lf")} | {
    "transfer_kv_all_layer" + s for s in ("", "_lf_pf", "_lf_ph")}
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.M)
MODIFIED = "Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules."


def spec(name):
    return json.loads((SPECS / (name + ".json")).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def operators():
    lib = next(x for x in spec("c10_libraries")["libraries"] if x["id"] == "sgl_kernel_common_ops")
    return MHA | {name.removeprefix("sgl_kernel::") for name in lib["entrypoints"]}


def registration(text):
    """Keep both original schema and implementation for every selected operator."""
    wanted = operators()
    matches = re.findall(r'(^  m\.(def|impl)\(\s*"(\w+).*?\);)', text, re.M | re.S)
    for kind in ("def", "impl"):
        names = [name for _, key, name in matches if key == kind and name in wanted]
        if sorted(names) != sorted(wanted):
            raise ValueError(f"Missing or duplicate {kind} for {wanted - set(names)}")
    head = text.split("TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {")[0]
    body = "\n".join(stmt for stmt, _, name in matches if name in wanted)
    return f"// {MODIFIED}\n{head}TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {{\n{body}\n}}\n"


def literal_includes(path, dirs):
    for name in INCLUDE.findall(path.read_text()):
        # These local headers are guarded by USE_ROCM or USE_MUSA. Only the
        # CUDA branches build in Grid. Do not copy other backends.
        if name.startswith("hip/") or name in {"pytorch_extension_utils_rocm.h", "sgl_kernel_musa_ops.h"}:
            continue
        for directory in (path.parent, *dirs):
            candidate = (directory / name).resolve()
            if candidate.is_file():
                yield candidate
                break


def native_files(source):
    """Follow local includes in every target, including first-party wrappers."""
    files = set()

    def trace(roots, dirs):
        seen = set()
        todo = list(roots)
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            seen.add(p)
            # Legacy paths in this checkout link to the licensed C++ subset.
            native = ROOT / "third_party/native"
            if source == VENDOR and p.is_relative_to(native):
                p = source / K / p.relative_to(native)
            if p.is_relative_to(source):
                files.add(p.relative_to(source))
            elif not p.is_relative_to(ROOT / "kernels/csrc"):
                raise ValueError(f"Unexpected include path: {p}")
            todo.extend(literal_includes(p, dirs))

    trace([source / AOT / "csrc" / name for name in COMMON],
          [source / AOT / "include", source / AOT / "csrc"])
    groups = {}
    for entry in spec("tvm_ffi_modules")["modules"]:
        family = entry.get("source_root", "jit/csrc")
        first_party = family.startswith("qvac_grid:")
        base = ROOT / family.split(":")[1] if first_party else source / K / family
        dirs = [source / JIT / "include", base]
        if first_party:
            dirs.append(source / JIT / "csrc")
        dirs.extend(base / inc for inc in entry.get("include_dirs", []))
        groups.setdefault(tuple(dirs), set()).update(base / f for f in entry["cuda_files"])
    for dirs, roots in groups.items():
        trace(roots, dirs)
    ngram = spec("ngram_corpus_sources")
    for name, digest in ngram["sha256"].items():
        rel = Path(ngram["source_dir"]) / name
        if sha(source / rel) != digest:
            raise ValueError(f"n-gram source changed: {rel}")
        files.add(rel)
    files.add(JIT / "csrc/distributed/registry.cuh")
    return files


def extraction(root):
    data = spec("python_kernel_modules")
    extractor = kernels.Extractor(root, data)
    for entry in data["modules"]:
        extractor.request(entry["module"], entry["kernels"])
    return extractor


def selected_python(module, rendered):
    # Preserve upstream comments containing attribution even when a helper or
    # a module-level docstring is omitted by the standalone extractor.
    comments = []
    for block in re.findall(r"(?m)(?:^[ \t]*#[^\n]*\n)+", module.source):
        if re.search(r"copyright|license|adapted|derived|ported|copied|https?://|based on", block, re.I):
            if block not in rendered:
                comments.append(block)
    # The sidecar still extracts these files. Restore upstream import names
    # here so its normal resolution and override checks run without changes.
    body = rendered.replace("from " + kernels.PACKAGE + ".", "from sglang.")
    return "# " + MODIFIED + "\n" + "".join(comments) + body


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def cute_files(source, out, copy):
    for entry in spec("cute_dsl_kernels")["kernels"]:
        if entry.get("source", "").startswith("python/sglang/"):
            copy(Path(entry["source"]))
        for relative in entry.get("sglang_source_files", []):
            copy(Path(relative))
        for pattern in entry.get("upstream_source_globs", []):
            for file in sorted(source.glob(pattern)):
                rel = file.relative_to(source)
                if not rel.is_relative_to(JIT / "utils"):
                    copy(rel)

    # The vision compiler imports FA4 by module name. Isolate that namespace
    # from site-packages without importing the SGLang server or its JIT driver.
    write(out / PY / "__init__.py", '"""QVAC Grid subset for the FA4 compiler only."""\n')
    for name in ("base.py", "_cuda.py"):
        copy(K / "arch" / name)
    write(out / K / "arch/__init__.py", """# QVAC Grid's CUDA-only sidecar.
from functools import cache
from ._cuda import CudaArch


@cache
def current_arch():
    return CudaArch()
""")
    write(out / JIT / "utils/__init__.py", """# QVAC Grid FA4 adapter for SGLang's CUDA architecture query.
from sglang.kernels.arch import current_arch


def is_arch_support_pdl():
    return current_arch().supports_pdl
""")
    # The sidecar always requests a process-local FA4 cache. Keep the upstream
    # in-memory implementation without the persistent cache or srt.environ.
    cache = out / JIT / "cute_aot_cache.py"
    text = cache.read_text()
    cls = next(node for node in ast.parse(text).body if isinstance(node, ast.ClassDef)
               and node.name == "JITCache")
    write(cache, f"# {MODIFIED}\nfrom __future__ import annotations\n"
          + "from typing import Any, Callable, Hashable\n\n"
          + "CompileKeyType = tuple[Hashable, ...]\nCallableFunction = Any\n\n\n"
          + ast.get_source_segment(text, cls) + "\n\n\ndef get_jit_cache(*args, **kwargs):\n"
          + "    return JITCache()\n")


def generate(source, out, stage):
    pin = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if pin != SGLANG_COMMIT:
        raise ValueError(f"Expected {SGLANG_COMMIT}, found {pin}")
    blobs = {}
    for line in subprocess.check_output(["git", "-C", source, "ls-tree", "-r", pin], text=True).splitlines():
        info, name = line.split("\t", 1)
        if info.startswith("100"):
            blobs[Path(name)] = info.split()[-1]

    def copy(rel, dest=out):
        data = (source / rel).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blobs[rel]:
            raise ValueError(f"Upstream file differs from pin: {rel}")
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    for rel in (Path("LICENSE"), AOT / "LICENSE", AOT / "THIRDPARTYNOTICES.txt",
                JIT / "csrc/deep_select/vendor/LICENSE",
                K / "ops/attention/flash_attn/cute/LICENSE",
                K / "ops/attention/flash_attn/cute/AUTHORS"):
        copy(rel)
    for rel in native_files(source):
        copy(rel)
    write(out / "common_ops.txt", "\n".join(COMMON) + "\n")
    extension = out / AOT / "csrc/common_extension.cc"
    write(extension, registration(extension.read_text()))

    # Patch only in staging. Discover helper imports on demand, so no unrelated
    # source tree (other accelerators, diffusion, etc.) is copied into the repo.
    rules = (ROOT / "cmake/QvacGridDependencies.cmake").read_text()
    patches = re.findall(r'"\$\{QVAC_GRID_PATCHES_DIR\}/sglang/([^"]+\.patch)"', rules)
    for name in patches:
        patch = ROOT / "patches/sglang" / name
        for path in re.findall(r"^--- a/(.+)$", patch.read_text(), re.M):
            copy(Path(path), stage)
        subprocess.run(["patch", "-f", "-p1", "-F", "0", "-i", patch], cwd=stage, check=True)
    header = AOT / "include/sgl_kernel_ops.h"
    write(out / header, f"// {MODIFIED}\n" + (stage / header).read_text())

    class StagedExtractor(kernels.Extractor):
        def load(self, name):
            rel = kernels.module_path(source, name).relative_to(source)
            if not (stage / rel).exists():
                copy(rel, stage)
            return super().load(name)

    data = spec("python_kernel_modules")
    original = StagedExtractor(stage, data)
    for entry in data["modules"]:
        original.request(entry["module"], entry["kernels"])
    for name, module in original.modules.items():
        write(out / module.path.relative_to(stage), selected_python(module, original.render(name)))
    reduced = extraction(out)
    for name in original.modules:
        if reduced.render(name) != original.render(name):
            raise ValueError(f"Changed extracted Python kernel: {name}")

    comm = PY / "srt/distributed/device_communicators"
    copy(comm / "configs/custom_all_reduce_v2.py")
    copy(comm / "symm_workspace.py")
    for entry in spec("inductor_kernels")["operations"].values():
        copy(Path(entry["source"]))
        if sha(out / entry["source"]) != entry["sha256"]:
            raise ValueError(f"Inductor source changed: {entry['source']}")
    cute_files(source, out, copy)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    for path in files:
        text = path.read_text()
        if re.search(r"proprietary to|non-commercial license|confidential and proprietary", text, re.I):
            raise ValueError(f"Review license before including {path}")
    write(out / "SHA256SUMS", f"# sgl-project/sglang {pin}\n" +
          "".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"{len(files)} files, {len(original.modules)} Python modules verified, "
          f"{len(operators())} C10 operators")


def split_sources(stage, selected):
    """Split a fresh staging directory into sibling native and legacy trees."""
    from native_package import export_sources

    native = stage / "native"
    export_sources(selected, native)
    for name in ("aot", "jit/include", "jit/csrc", "kda_kernels/csrc"):
        path = selected / K / name
        # Keep the original in temporary storage until both trees are ready.
        path.rename(stage / name.replace("/", "-"))
        path.symlink_to(os.path.relpath(native / name, path.parent), target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=VENDOR)
    parser.add_argument("--split-native", action="store_true",
                        help="place shared C++ inputs in a sibling native directory")
    args = parser.parse_args()
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    native = out.parent / "native"
    if args.split_native and (native == out or native.exists() or native.is_symlink()):
        parser.error(f"Choose a fresh parent directory for {native}")
    if out.exists() or out.is_symlink():
        parser.error(f"{out} already exists. Choose a new --output directory.")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        generate(args.source.resolve(), stage / "selected", stage)
        if args.split_native:
            split_sources(stage, stage / "selected")
            (stage / "native").rename(native)
        (stage / "selected").rename(out)


if __name__ == "__main__":
    main()
