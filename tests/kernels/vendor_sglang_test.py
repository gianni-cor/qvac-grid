"""Check the SGLang source subset without an upstream checkout or a GPU."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/aot"))
import custom_all_reduce_v2_config as comm
import vendor_sglang as vendor
from vendor_sglang import AOT, VENDOR, spec


class VendorTests(unittest.TestCase):
    def test_split_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp)
            selected = stage / "selected"
            shutil.copytree(VENDOR, selected)
            vendor.split_sources(stage, selected)
            legacy = selected.rename(stage / "sglang")
            self.assertEqual((stage / "native/sources.json").read_bytes(),
                             (ROOT / "third_party/native/sources.json").read_bytes())
            for line in (legacy / "SHA256SUMS").read_text().splitlines()[1:]:
                digest, name = line.split("  ", 1)
                self.assertEqual(vendor.sha(legacy / name), digest)

    def test_inventory(self):
        manifest = VENDOR / "SHA256SUMS"
        pin, *lines = manifest.read_text().splitlines()
        self.assertEqual(pin, "# sgl-project/sglang " + vendor.SGLANG_COMMIT)
        files = {path.relative_to(VENDOR).as_posix(): vendor.sha(path)
                 for base, _, names in os.walk(VENDOR, followlinks=True)
                 for name in names for path in [Path(base) / name] if path.is_file()
                 and path != manifest and "__pycache__" not in path.parts}
        self.assertEqual(lines, [f"{files[name]}  {name}" for name in sorted(files)])
        self.assertFalse(any(path.endswith((".mu", ".so", ".cubin")) or "/diffusion/" in path
                             for path in files))
        for path in VENDOR.rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")

    def test_cmake_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "probe.cmake"
            script.write_text(f"""
cmake_minimum_required(VERSION 3.22)
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "")
include("{ROOT}/cmake/QvacGridDependencies.cmake")
qvac_grid_fetch_sglang(selected)
if(NOT selected STREQUAL "{VENDOR}")
  message(FATAL_ERROR "Default SGLang root differs from the vendor tree")
endif()
""")
            subprocess.run(["cmake", "-P", script], cwd=temp, check=True)
            # Exercise the rejection path without modifying the checkout.
            (Path(temp) / "SHA256SUMS").write_text(
                f"# sgl-project/sglang {vendor.SGLANG_COMMIT}\n" + "0" * 64 + "  probe.cmake\n")
            with script.open("a") as out:
                out.write(f'qvac_grid_verify_sglang("{temp}")\n')
            bad = subprocess.run(["cmake", "-P", script], cwd=temp, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("hash mismatch", bad.stderr)

    def test_dispatcher(self):
        source = (VENDOR / AOT / "csrc/common_extension.cc").read_text()
        expected = vendor.operators()
        for kind in ("def", "impl"):
            entries = re.findall(r'm\.' + kind + r'\(\s*"(\w+)', source)
            self.assertEqual(sorted(entries), sorted(expected))
        # Account for the layout-dependent names composed by MHAOps.
        for load, backup in (("", ""), ("_pf_lf", "_lf_pf"), ("_ph_lf", "_lf_ph")):
            self.assertIn("transfer_kv_per_layer" + load, expected)
            self.assertIn("transfer_kv_all_layer" + backup, expected)
        files = (VENDOR / "common_ops.txt").read_text().splitlines()
        self.assertEqual(files, list(vendor.COMMON))
        definitions = "\n".join((VENDOR / AOT / "csrc" / name).read_text()
                                for name in files if name.endswith(".cu"))
        for function in re.findall(r'&(\w+)\);', source):
            if function not in {"rmsnorm", "gemma_rmsnorm"}:  # FlashInfer norm.cu
                self.assertRegex(definitions, r"\bvoid\s+" + function + r"\s*\(")

    def test_all_targets(self):
        native = vendor.native_files(VENDOR)
        for family in ("aot", "jit", "kda_kernels"):
            for path in (VENDOR / vendor.K / family).rglob("*"):
                if path.suffix in {".cu", ".cpp", ".cc", ".cuh", ".h", ".hpp", ".inl"}:
                    self.assertIn(path.relative_to(VENDOR), native)
        targets = {p.name for p in (ROOT / "kernels/packages").iterdir() if p.is_dir()}
        self.assertEqual(targets, {t for m in spec("tvm_ffi_modules")["modules"] for t in m["targets"]})
        for manifest in (ROOT / "kernels/packages").glob("*/*/manifest.json"):
            template = json.loads(manifest.read_text())
            for data in template.get("data_files", []):
                if data["name"] == "custom_all_reduce_v2":
                    table = comm.build_table(VENDOR, manifest.parents[1].name)
                    self.assertEqual(table["workspace_abi"], "shared_epoch_v1")
                    # SM103 templates from an earlier pin require target_profile preparation.
                    if template["upstream_sglang_commit"] == vendor.SGLANG_COMMIT:
                        payload = (json.dumps(table, indent=2) + "\n").encode()
                        self.assertEqual(hashlib.sha256(payload).hexdigest(), data["sha256"])

    def test_fa4_imports(self):
        # Resolve upstream imports without loading torch, cutlass or CUDA on CI.
        base = VENDOR / "python"
        for module in (base / "sglang/kernels/ops/attention/flash_attn").rglob("*.py"):
            for node in ast.walk(ast.parse(module.read_text())):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    if name.startswith("sglang."):
                        path = base.joinpath(*name.split("."))
                        self.assertTrue(path.is_dir() or path.with_suffix(".py").is_file(), name)

    def test_sidecar(self):
        extractor = vendor.extraction(VENDOR)
        for name in extractor.modules:
            ast.parse(extractor.render(name))
        for entry in spec("cute_dsl_kernels")["kernels"]:
            for name in entry.get("sglang_source_files", []) + [entry.get("source", "")]:
                if name.startswith("python/sglang/"):
                    self.assertTrue((VENDOR / name).is_file(), name)
            for pattern in entry.get("upstream_source_globs", []):
                self.assertTrue(any(VENDOR.glob(pattern)), pattern)
        for op in spec("inductor_kernels")["operations"].values():
            self.assertEqual(vendor.sha(VENDOR / op["source"]), op["sha256"])


if __name__ == "__main__":
    if not VENDOR.exists():
        print(f"missing vendor test input: {VENDOR}")
        sys.exit(77)
    unittest.main()
