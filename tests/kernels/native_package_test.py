"""Exercise the native package importer and production C++ compatibility checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/aot"))
import build_package
import native_package as native


def check_package(directory, models, package, error=None):
    registry = directory / "models.json"
    manifest = directory / "manifest.json"
    registry.write_text(json.dumps(models))
    manifest.write_text(json.dumps(package))
    result = subprocess.run([sys.argv[1], registry, manifest], capture_output=True, text=True)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1 and error in result.stderr, result.stderr


def test_packages(directory):
    legacy = json.loads((ROOT / "registry/models.json").read_text())
    models = native.registry(legacy)
    assert "upstream_commit" not in models
    assert all("upstream_module" not in entry for entry in models["entries"])
    templates = sorted((ROOT / "kernels/packages/sm90").glob("*/manifest.json"))
    assert templates
    for template in templates:
        source = json.loads(template.read_text())
        package = native.manifest(source)
        assert "upstream_sglang_commit" not in package
        assert all(not row["semantic_operation"].startswith("sgl_kernel_jit_")
                   for row in package["kernels"])
        assert not any(row["abi_kind"] == "tvm_ffi_safe_call" for row in package["kernels"])
        for row in package["kernels"]:
            if row["abi_kind"] == "native_cpp":
                assert all(name.startswith("qvac_grid_call_") for name in row["entrypoints"])
        check_package(directory, models, dict(package, data_revision="another-data-release"))
    check_package(directory, models, dict(package, kernel_abi="unknown"), "Unsupported Grid kernel ABI")
    check_package(directory, dict(models, kernel_abi="unknown"), package, "registry kernel ABI")
    check_package(directory, models, dict(package, triton_runtime_compile=False), "triton_runtime_compile")
    check_package(directory, dict(legacy, upstream_commit="invalid"), package, "another kernel source commit")
    check_package(directory, models, dict(source, upstream_sglang_commit="invalid"), "pinned runtime")
    entry = next(row for row in package["kernels"] if row["abi_kind"] == "native_cpp")
    layout = entry["argument_layout"]
    entry["argument_layout"] = ["legacy"]
    check_package(directory, models, package, "argument layout")
    entry["argument_layout"] = layout
    symbol = entry["symbol"]
    entry["entrypoints"][0] = entry["symbol"] = "__tvm_ffi_old"
    check_package(directory, models, package, "incompatible entrypoint")
    entry["entrypoints"][0] = entry["symbol"] = symbol
    dispatcher = next(row for row in package["kernels"] if row["symbol"].startswith("qvac_grid::"))
    dispatcher["entrypoints"][0] = dispatcher["symbol"] = "sgl_kernel::legacy"
    check_package(directory, models, package, "unqualified operator")


def test_assembly(directory):
    template = directory / "template"
    template.mkdir()
    specs = ROOT / "kernels/specs/sm90"
    source = json.loads((ROOT / "kernels/packages/sm90/glm5_next/manifest.json").read_text())
    module = next(row for row in source["kernels"] if row["abi_kind"] == "tvm_ffi_safe_call")
    source["kernels"] = [next(row for row in source["kernels"] if row["symbol"].startswith("sgl_kernel::"))]
    table = "custom_all_reduce_v2.json"
    source["data_files"] = [next(row for row in source["data_files"] if row["file"] == table)]
    source["kernels"].append(module)
    (template / "manifest.json").write_text(json.dumps(source))
    record = native.kernel(source["kernels"][0])
    binary = directory / record["file"]
    binary.write_bytes(b"test dispatcher")
    receipt = binary.with_name(binary.name + ".provenance.json")
    metadata = dict(producer="test", component="test", cuda_compiler="test", cxx_compiler="test",
                    sources_sha256="a" * 64, dependencies={"kernel_abi": native.ABI})
    receipt.write_text(json.dumps(metadata))
    entry = native.kernel(module)
    library = directory / entry["file"]
    library.write_bytes(b"test native module")
    module_receipt = library.with_name(library.name + ".provenance.json")
    module_receipt.write_text(json.dumps(dict(metadata, symbols=entry["entrypoints"])))
    output = directory / "package"
    build_package.build_package(template, directory, output, None, native_specs=specs)
    original = (output / "manifest.json").read_bytes()
    check_package(directory, native.registry(json.loads((ROOT / "registry/models.json").read_text())),
                  json.loads(original))
    assert (output / table).read_bytes() == (specs / table).read_bytes()
    for deps in ({}, {"kernel_abi": "unknown"}):
        receipt.write_text(json.dumps(dict(metadata, dependencies=deps)))
        try:
            build_package.build_package(template, directory, output, None, native_specs=specs)
        except build_package.PackageError as exc:
            assert "ABI" in str(exc)
        else:
            raise AssertionError("accepted incompatible dispatcher")
        assert (output / "manifest.json").read_bytes() == original

    receipt.write_text(json.dumps(metadata))
    for bad in (metadata, dict(metadata, symbols=entry["entrypoints"],
                               dependencies={"kernel_abi": native.ABI, "apache_tvm_ffi": "old"})):
        module_receipt.write_text(json.dumps(bad))
        try:
            build_package.build_package(template, directory, output, None, native_specs=specs)
        except build_package.PackageError as exc:
            assert "native C++" in str(exc)
        else:
            raise AssertionError("accepted incompatible native module")
        assert (output / "manifest.json").read_bytes() == original


def test_export(directory):
    if (ROOT / "third_party/native").is_dir():
        native.verify_sources(ROOT / "third_party/native")
    vendor = ROOT / "third_party/sglang"
    if not vendor.exists():
        return  # Standalone builds have already verified their supplied export at configure time.
    sources = directory / "export"
    native.export_sources(vendor, sources)
    native.verify_sources(sources)
    assert not list(sources.rglob("*.py"))
    for name in ("common_ops.txt", "sources.json"):
        path = sources / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        try:
            native.verify_sources(sources)
        except ValueError as exc:
            assert "hash mismatch" in str(exc) or "inventory" in str(exc)
        else:
            raise AssertionError(f"accepted modified {name}")
        path.write_bytes(original)


with tempfile.TemporaryDirectory() as tmp:
    test_packages(Path(tmp))
    test_assembly(Path(tmp))
    test_export(Path(tmp))
