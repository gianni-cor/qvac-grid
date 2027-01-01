#!/usr/bin/env python3
"""tools/aot/build_package.py on a synthetic template and fake build outputs.

No GPU, compiler or source checkout: the "kernels" are a few bytes each, and
custom_all_reduce_v2.json comes from a synthetic target spec.
Checks that every listed file is packaged with rewritten records, that missing
outputs fail by name, that rebuilt files differing from the validated hashes
are reported (and fail with --require-identical), and that stale files and
packages are removed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "aot" / "build_package.py"
KERNELS = {"libk_one_sm90a.so": b"kernel one", "libk_two_sm90a.so": b"kernel two"}
REVISION = "a" * 40


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def provenance(name: str) -> dict:
    return {"producer": "test", "component": name, "cuda_compiler": "nvcc test",
            "cxx_compiler": "c++ test", "dependencies": {"kernel_abi": "qvac_grid.cuda.v2"}, "symbols": ["qvac_grid_call_test"],
            "sources_sha256": sha(name.encode())}


class Fixture:
    """A template, an AOT output directory and a stand-in source under root."""

    def __init__(self, root: Path):
        self.root = root
        self.template = root / "packages" / "sm90" / "pkg"
        self.built = root / "aot"
        self.specs = root / "specs" / "sm90"
        self.output = root / "out" / "pkg"
        for path in (self.template, self.built, self.specs):
            path.mkdir(parents=True)
        for name, data in KERNELS.items():
            self.write_built(name, data)
        tuning = b'{"recorded": true}\n'
        (self.template / "tuning.json").write_bytes(tuning)
        car = b'{"world_sizes":{"2":{"num_pull_blocks":{"sm_count":true,"max":96}}}}'
        (self.specs / "custom_all_reduce_v2.json").write_bytes(car)
        self.manifest = {
            "format_version": 5, "kernel_abi": "qvac_grid.cuda.v2", "manifest_id": "test-pkg", "target": "sm90",
            "data_revision": REVISION,
            "architectures": ["TestForCausalLM"],
            "kernels": [{"file": name, "sha256": sha(data), "bytes": len(data),
                         "semantic_operation": name.split("_sm90a")[0],
                         "abi_kind": "native_cpp", "entrypoints": ["qvac_grid_call_test"],
                         "source_sha256": "0" * 64, "instantiation_sha256": "0" * 64}
                        for name, data in KERNELS.items()],
            "data_files": [
                {"name": "custom_all_reduce_v2", "file": "custom_all_reduce_v2.json",
                 "sha256": sha(car), "bytes": len(car)},
                {"name": "tuning", "file": "tuning.json", "sha256": sha(tuning),
                 "bytes": len(tuning)},
            ],
        }
        self.write_manifest()

    def write_built(self, name: str, data: bytes) -> None:
        (self.built / name).write_bytes(data)
        (self.built / f"{name}.provenance.json").write_text(json.dumps(provenance(name)))

    def write_manifest(self) -> None:
        (self.template / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n")

    def run(self, *extra: str, template: Path | None = None,
            output: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-I", str(TOOL), "--template", str(template or self.template),
             "--built", str(self.built), "--output", str(output or self.output),
             "--native-specs", str(self.specs), *extra],
            capture_output=True, text=True)


class BuildPackage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_packages_every_listed_file(self):
        (self.fx.output).mkdir(parents=True)
        (self.fx.output / "stale.so").write_bytes(b"stale")
        result = self.fx.run("--require-identical")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("identical to the validated package", result.stdout)
        self.assertFalse((self.fx.output / "stale.so").exists())
        manifest = json.loads((self.fx.output / "manifest.json").read_text())
        self.assertEqual(manifest["package_template"], {
            "name": "sm90/pkg",
            "manifest_sha256": sha((self.fx.template / "manifest.json").read_bytes())})
        for record in manifest["kernels"]:
            data = (self.fx.output / record["file"]).read_bytes()
            self.assertEqual(data, KERNELS[record["file"]])
            self.assertEqual((record["sha256"], record["bytes"]), (sha(data), len(data)))
            self.assertEqual(record["provenance"]["component"], record["file"])
            self.assertEqual(record["source_sha256"], sha(record["file"].encode()))
        for record in manifest["data_files"]:
            data = (self.fx.output / record["file"]).read_bytes()
            self.assertEqual((record["sha256"], record["bytes"]), (sha(data), len(data)))
        table = json.loads((self.fx.output / "custom_all_reduce_v2.json").read_text())
        self.assertEqual(table["world_sizes"]["2"]["num_pull_blocks"],
                         {"sm_count": True, "max": 96})

    def test_missing_output_fails_by_name(self):
        (self.fx.built / "libk_two_sm90a.so").unlink()
        (self.fx.built / "libk_one_sm90a.so.provenance.json").unlink()
        result = self.fx.run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("libk_two_sm90a.so", result.stderr)
        self.assertIn("libk_one_sm90a.so.provenance.json", result.stderr)
        self.assertFalse((self.fx.output / "manifest.json").exists())

    def test_legacy_cli_rejected(self):
        for flag in ("--upstream-revision", "--sglang-source"):
            result = self.fx.run(flag, "old")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unrecognized arguments", result.stderr)
            self.assertFalse(self.fx.output.exists())

    def test_legacy_dependencies_preserve_existing_package(self):
        self.assertEqual(self.fx.run().returncode, 0)
        before = {p.name: p.read_bytes() for p in self.fx.output.iterdir()}
        path = self.fx.built / "libk_two_sm90a.so.provenance.json"
        receipt = json.loads(path.read_text())
        receipt["dependencies"]["sglang"] = "b" * 40
        path.write_text(json.dumps(receipt))
        self.fx.write_built("libk_one_sm90a.so", b"new first binary")
        result = self.fx.run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("libk_two_sm90a.so has legacy kernel dependencies", result.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in self.fx.output.iterdir()}, before)

    def test_prepared_template_keeps_reference_provenance(self):
        self.fx.manifest.update(reference_revision="b" * 40, preparation_only=True)
        self.fx.write_manifest()
        result = self.fx.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads((self.fx.output / "manifest.json").read_text())
        self.assertEqual(output["data_revision"], REVISION)
        self.assertEqual(output["reference_revision"], "b" * 40)
        self.assertTrue(output["preparation_only"])

    def test_rebuilt_file_with_another_hash_is_reported(self):
        self.fx.write_built("libk_one_sm90a.so", b"rebuilt kernel one")
        result = self.fx.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("warning: sm90/pkg: libk_one_sm90a.so: sha256", result.stdout)
        manifest = json.loads((self.fx.output / "manifest.json").read_text())
        record = next(r for r in manifest["kernels"] if r["file"] == "libk_one_sm90a.so")
        self.assertEqual(record["sha256"], sha(b"rebuilt kernel one"))
        self.assertEqual(record["bytes"], len(b"rebuilt kernel one"))

        result = self.fx.run("--require-identical")
        self.assertEqual(result.returncode, 1)
        self.assertIn("error: sm90/pkg: libk_one_sm90a.so: sha256", result.stdout)

    def test_generated_data_with_another_hash_is_reported(self):
        self.fx.manifest["data_files"][0]["sha256"] = "1" * 64
        self.fx.write_manifest()
        result = self.fx.run("--require-identical")
        self.assertEqual(result.returncode, 1)
        self.assertIn("template record of custom_all_reduce_v2.json", result.stderr)

    def test_target_specs_required(self):
        result = subprocess.run(
            [sys.executable, "-I", str(TOOL), "--template", str(self.fx.template),
             "--built", str(self.fx.built), "--output", str(self.fx.output)],
            capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--native-specs", result.stderr)

    def test_template_data_record_must_match_its_file(self):
        (self.fx.template / "tuning.json").write_bytes(b"{}\n")
        result = self.fx.run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tuning.json", result.stderr)

    def test_unknown_data_file_fails(self):
        self.fx.manifest["data_files"].append(
            {"name": "serving", "file": "serving.json", "sha256": "0" * 64, "bytes": 1})
        self.fx.write_manifest()
        result = self.fx.run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing template data", result.stderr)

    def test_target_directory_builds_every_template_and_drops_stale_packages(self):
        output = self.fx.root / "out-target"
        (output / "gone").mkdir(parents=True)
        (output / "gone" / "manifest.json").write_text("{}")
        result = self.fx.run(template=self.fx.template.parent, output=output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((output / "pkg" / "manifest.json").is_file())
        self.assertFalse((output / "gone").exists())

    def test_target_directory_stores_kernels_of_several_packages_once(self):
        # A second template that lists libk_one but not the cubin.
        second = self.fx.template.parent / "pkg2"
        second.mkdir()
        manifest = json.loads(json.dumps(self.fx.manifest))
        manifest["manifest_id"] = "test-pkg2"
        manifest["kernels"] = [r for r in manifest["kernels"] if r["file"] == "libk_one_sm90a.so"]
        (second / "tuning.json").write_bytes((self.fx.template / "tuning.json").read_bytes())
        (second / "manifest.json").write_text(json.dumps(manifest))
        output = self.fx.root / "out-target"
        result = self.fx.run("--require-identical", template=self.fx.template.parent, output=output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        sys.path.insert(0, str(ROOT / "tools" / "aot"))
        from package_layout import kernel_path
        stored = output / "_shared" / sha(KERNELS["libk_one_sm90a.so"]) / "libk_one_sm90a.so"
        self.assertEqual(stored.read_bytes(), KERNELS["libk_one_sm90a.so"])
        for package in ("pkg", "pkg2"):
            records = {r["file"]: r for r in
                       json.loads((output / package / "manifest.json").read_text())["kernels"]}
            self.assertTrue(records["libk_one_sm90a.so"]["shared"])
            self.assertFalse((output / package / "libk_one_sm90a.so").exists())
            for record in records.values():
                data = kernel_path(output / package, record).read_bytes()
                self.assertEqual((record["sha256"], record["bytes"]), (sha(data), len(data)))
        unshared = json.loads((output / "pkg" / "manifest.json").read_text())["kernels"]
        cubin = next(r for r in unshared if r["file"] == "libk_two_sm90a.so")
        self.assertNotIn("shared", cubin)
        self.assertTrue((output / "pkg" / "libk_two_sm90a.so").is_file())

        # Once one package lists the kernel, it moves back into that package and
        # the stale shared copy is removed.
        shutil.rmtree(second)
        result = self.fx.run(template=self.fx.template.parent, output=output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((output / "_shared").exists())
        self.assertFalse((output / "pkg2").exists())
        self.assertEqual((output / "pkg" / "libk_one_sm90a.so").read_bytes(),
                         KERNELS["libk_one_sm90a.so"])
        records = json.loads((output / "pkg" / "manifest.json").read_text())["kernels"]
        self.assertFalse(any(r.get("shared") for r in records))


class RefreshTemplates(unittest.TestCase):
    """qvac_grid_refresh_packages: refresh_package.py --records-only --data-from
    records a build's hashes in the templates without copying binaries."""

    def test_records_new_hashes_without_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            fx.write_built("libk_one_sm90a.so", b"rebuilt kernel one")
            self.assertEqual(fx.run().returncode, 0)
            car = (fx.output / "custom_all_reduce_v2.json").read_bytes()
            fx.manifest["data_files"][0]["sha256"] = "1" * 64
            fx.write_manifest()
            result = subprocess.run(
                [sys.executable, "-I", str(ROOT / "tools/aot/refresh_package.py"),
                 "--built", str(fx.built), "--packages", str(fx.template.parent),
                 "--records-only", "--data-from", str(fx.output.parent)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(sorted(p.name for p in fx.template.iterdir()),
                             ["manifest.json", "tuning.json"])
            manifest = json.loads((fx.template / "manifest.json").read_text())
            record = next(r for r in manifest["kernels"] if r["file"] == "libk_one_sm90a.so")
            self.assertEqual(record["sha256"], sha(b"rebuilt kernel one"))
            self.assertEqual(manifest["data_files"][0]["sha256"], sha(car))


if __name__ == "__main__":
    unittest.main()
