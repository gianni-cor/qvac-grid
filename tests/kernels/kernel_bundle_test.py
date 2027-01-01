#!/usr/bin/env python3
"""CPU export/licensing and actual C++ bundle-only protocol tests; no compiler sidecar."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/aot"))
import kernel_bundle as bundle
import license_inventory
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))


PROBE = sys.argv.pop(1) if len(sys.argv) > 1 else None
ARGS_PROBE = sys.argv.pop(1) if len(sys.argv) > 1 else None

class BundleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"])
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.package = self.root / "manifest.json"
        self.package.write_text('{"manifest_id":"synthetic-sm90"}')
        self.package_hash = bundle.sha(self.package)
        self.records = self.root / "records"
        self.binary = self.root / "external-cache" / "kernel.cubin"
        self.binary.parent.mkdir()
        self.binary.write_bytes(b"test kernel bytes")
        self.request = dict(kernel="test.kernel", key="shape", arch=90)
        self.reply = dict(cubin=str(self.binary), symbol="test_symbol", num_warps=4,
                          shared=64, launch_pdl=False, cluster_size=1,
                          provenance=dict(compiler="synthetic", release="test", source_sha256="a" * 64))
        self.record(self.request, self.reply)

    def record(self, request, reply):
        identity = json.dumps(request, sort_keys=True, separators=(",", ":"))
        bundle.record_reply(self.records, dict(request, bundle_identity=identity,
                            bundle_package=self.package_hash, device=7), reply)

    def export(self, install_roots=()):
        return bundle.export_bundle(self.records, self.package, 90, self.root / "bundles", install_roots)

    def probe(self, root, key="shape", install_root=None):
        if not PROBE:
            self.skipTest("C++ probe not supplied")
        request = key if isinstance(key, dict) else dict(self.request, key=key)
        return subprocess.run([PROBE, str(root.parent.parent), self.package_hash, json.dumps(request),
                               *([str(install_root)] if install_root else [])],
                              capture_output=True, text=True)

    def test_roundtrip_relocation_and_all_families(self):
        installed = self.root / "installed"
        metadata = installed / "synthetic-1.dist-info"
        metadata.mkdir(parents=True)
        (metadata / "METADATA").write_text("Name: synthetic\nVersion: 1\n")
        (metadata / "RECORD").write_text("module.so,,\nsynthetic-1.dist-info/METADATA,,\n")
        library = installed / "module.so"
        library.write_bytes(b"installed test module")
        requests = {"shape": self.request}
        for family in ("flashinfer", "flashinfer_cubin", "deep_gemm", "tilelang"):
            request = dict(type=family, entry={"shape": 128}, arch=90)
            reply = self.reply
            if family == "flashinfer":
                request = dict(type=family, operation="test.operation", recipe_sha256="a" * 64, arch=90)
                reply = dict(path=str(library), abi_kind="tvm_ffi", symbols=["test_symbol"],
                             sha256=bundle.sha(library), provenance=self.reply["provenance"])
            elif family == "flashinfer_cubin":
                request = dict(type=family, name="test.cubin", sha256="a" * 64, arch=90)
                reply = dict(path=str(library), provenance=self.reply["provenance"])
            elif family == "tilelang":
                request["multiprocessors"] = 132
                reply = dict(self.reply, threads=128)
            requests[family] = request
            self.record(request, reply)
        # Never record CuTe, including its runtime, even when present in the warm cache.
        bundle.record_reply(self.records, dict(type="cute_dsl"), dict(cute_dsl_runtime="forbidden"))
        bundle.record_reply(self.records, dict(type="cute_dsl_prepare"), dict(cached=False))
        exported = self.export([installed])
        moved = self.root / "relocated" / self.package_hash / "sm90"
        moved.parent.mkdir(parents=True)
        shutil.move(exported, moved)
        shutil.rmtree(self.binary.parent)
        manifest = bundle.validate_bundle(moved)
        self.assertEqual(len(manifest["entries"]), 5)
        inventory = license_inventory.bundle_inventory(moved)
        self.assertEqual((moved / "LICENSE_INVENTORY.md").read_text(), inventory)
        self.assertNotIn("libcute_dsl_runtime.so", inventory)
        for family in ("shape", "flashinfer", "flashinfer_cubin", "deep_gemm", "tilelang"):
            result = self.probe(moved, requests[family], installed)
            self.assertEqual(result.returncode, 0, result.stderr)
        miss = self.probe(moved, "new-shape")
        self.assertEqual(miss.returncode, 1)
        self.assertIn("kernel bundle miss: key=", miss.stderr)
        self.assertIn("new-shape", miss.stderr)
        self.assertIn("--kernel-bundle-install-root", self.probe(moved, requests["flashinfer"]).stderr)
        self.assertFalse(any(p.name == "module.so" for p in moved.rglob("*")))
        (metadata / "METADATA").write_text("Name: synthetic\nVersion: 2\n")
        self.assertIn("identity mismatch", self.probe(moved, requests["flashinfer"], installed).stderr)

    def test_derived_kernel_notices(self):
        notices = {
            "qvac_grid_triton_kernels.qvac_grid.fused_indexer_prefill._score_32_heads": "sglang-indexer-NOTICE.txt",
            "qvac_grid_triton_kernels.qvac_grid.grouped_moe_finalize._finalize_shared": "sglang-moe-finalize-NOTICE.txt",
            "qvac_grid_triton_kernels.qvac_grid.qsa_sparse_decode._qsa_sparse_decode_split": "sglang-qsa-sparse-decode-NOTICE.txt",
            "qvac_grid_triton_kernels.qvac_grid.qsa_sparse_decode._qsa_sparse_decode_merge": "sglang-qsa-sparse-decode-NOTICE.txt",
        }
        for kernel in notices:
            self.record(dict(self.request, kernel=kernel), self.reply)
        output = self.export()
        inventory = license_inventory.bundle_inventory(output)
        for entry in bundle.validate_bundle(output)["entries"]:
            files = [item["path"] for item in entry["licenses"]]
            own = notices.get(json.loads(entry["identity"])["kernel"])
            for notice in set(notices.values()):
                self.assertEqual("licenses/" + notice in files, notice == own)
                self.assertIn(notice, inventory)

    def test_installable_runtime_is_never_copied(self):
        runtime = self.binary.with_name("libtvm_runtime.so")
        runtime.write_bytes(b"installed runtime")
        self.record(dict(type="tilelang", entry={"shape": 128}, arch=90),
                    dict(self.reply, tvm_runtime=str(runtime)))
        with self.assertRaisesRegex(ValueError, "referenced, not copied"):
            self.export()

    def test_package_externalization_and_binding(self):
        installed = self.root / "installed"
        metadata = installed / "synthetic-1.dist-info"
        metadata.mkdir(parents=True)
        (metadata / "METADATA").write_text("Name: synthetic\nVersion: 1\n")
        (metadata / "RECORD").write_text("module.so,,\nsynthetic-1.dist-info/METADATA,,\n")
        library = installed / "module.so"
        library.write_bytes(b"vendor kernel")
        original = self.root / "package"
        original.mkdir()
        (original / "ours.so").write_bytes(b"local kernel")
        (original / "manifest.json").write_text(json.dumps(dict(
            format_version=5, manifest_id="alias-test", target="sm90",
            architectures=["Qwen4ExpForConditionalGeneration"],
            kernel_abi="qvac_grid.cuda.v2", data_revision="test", triton_runtime_compile=True,
            kernels=[dict(file="ours.so", sha256="old", bytes=12,
                          architecture="Qwen4ExpForConditionalGeneration", sm_target="sm90",
                          dtype="mixed", tensor_parallel_size=1, forward_mode="all",
                          semantic_operation="alias", abi_kind="native_cpp", entrypoints=["qvac_grid_call_test"],
                          argument_layout=["Context","const Value*","size_t","Value*"],
                          grid_rule="module_managed", block_rule="module_managed", workspace_rule="module_managed",
                          source_sha256="a"*64, instantiation_sha256="b"*64,
                          instantiation_arguments=[], threads_per_block=0, cluster_size=1)])))
        destination = self.root / "stripped-package"
        manifest = bundle.externalize_package(original / "manifest.json", destination,
            bundle.InstalledPackages([installed]), {"ours.so": library})
        self.assertFalse((destination / "ours.so").exists())
        data = json.loads(manifest.read_text())
        self.assertEqual(data["installed_files"]["ours.so"]["distribution"], "synthetic")
        self.assertEqual(data["kernels"][0]["sha256"], bundle.sha(library))
        bundle.bind_package(manifest, [installed])
        self.assertTrue((destination / "ours.so").is_symlink())
        self.assertEqual((destination / "ours.so").resolve(), library)
        if PROBE:
            result = subprocess.run([PROBE, str(manifest), "ours.so", "package-alias"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            unknown = subprocess.run([PROBE, str(manifest), "unlisted.so", "package-alias"],
                                     capture_output=True, text=True)
            self.assertIn("absent from manifest", unknown.stderr)
        library.write_bytes(b"wrong vendor kernel")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            bundle.bind_package(manifest, [installed])

    def test_externalized_package_carries_its_shared_kernels(self):
        # <target>/<package> whose kernel lives in <target>/_shared/<sha256>/.
        target = self.root / "sm90"
        original = target / "pkg"
        original.mkdir(parents=True)
        data = b"kernel two packages list"
        stored = target / "_shared" / hashlib.sha256(data).hexdigest() / "both.so"
        stored.parent.mkdir(parents=True)
        stored.write_bytes(data)
        (original / "manifest.json").write_text(json.dumps(dict(
            format_version=1, manifest_id="shared-test", target="sm90",
            architectures=["Qwen4ExpForConditionalGeneration"],
            kernels=[dict(file="both.so", sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                          shared=True)])))
        destination = self.root / "elsewhere" / "pkg"
        manifest = bundle.externalize_package(original / "manifest.json", destination,
                                              bundle.InstalledPackages([]), {})
        self.assertEqual((destination / "both.so").read_bytes(), data)
        self.assertNotIn("shared", json.loads(manifest.read_text())["kernels"][0])

    def test_corruption_and_escaping_paths(self):
        root = self.export()
        manifest_path = root / "bundle.json"
        manifest = json.loads(manifest_path.read_text())
        artifact = manifest["entries"][0]["files"]["cubin"]
        (root / artifact["path"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            bundle.validate_bundle(root)
        self.assertIn("SHA-256 mismatch", self.probe(root).stderr)
        artifact["path"] = str(self.binary)
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            bundle.validate_bundle(root)
        self.assertIn("invalid kernel bundle path", self.probe(root).stderr)

    def test_licenses_and_forbidden_family(self):
        root = self.export()
        path = root / "bundle.json"
        manifest = json.loads(path.read_text())
        manifest["entries"][0]["licenses"] = manifest["entries"][0]["licenses"][:1]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "license closure"):
            license_inventory.bundle_inventory(root)
        manifest["entries"][0]["family"] = "cute_dsl"
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            bundle.validate_bundle(root)
        self.assertIn("forbidden", self.probe(root).stderr)

    def test_native_server_rejects_runtime_compilation_flags(self):
        if not ARGS_PROBE:
            self.skipTest("server argument probe not supplied")
        for flag in ("--kernel-bundle", "--kernel-bundle-record-dir", "--kernel-bundle-install-root",
                     "--triton-compile-python", "--triton-compile-sglang-source", "--triton-compile-cache-dir"):
            result = subprocess.run([ARGS_PROBE, "--model", "synthetic", "--artifacts", "synthetic",
                                     flag, "/path with spaces"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(flag, result.stderr)

    def test_conflicting_producer_and_cache_mutation(self):
        reply = dict(self.reply, provenance={"compiler": "different"})
        with self.assertRaisesRegex(ValueError, "conflicting bundle producer"):
            self.record(self.request, reply)
        self.binary.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed or forbidden"):
            self.export()

if __name__ == "__main__":
    unittest.main()
