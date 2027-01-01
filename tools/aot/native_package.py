"""Prepare the native CUDA source tree and Grid package contracts.

Only the importer knows the original checkout layout. Serving and kernel
sub-builds consume the exported C++ tree and the versioned Grid ABI.
"""
import argparse
import hashlib
import json
from pathlib import Path

from native_codegen import read_spec, write

ABI = "qvac_grid.cuda.v2"
COMMON = "qvac_grid::"
FA3 = "qvac_grid_fa3::"


def export_sources(vendor, output):
    """Export only audited C++ inputs. Keep licenses and original source paths."""
    inventory = {}
    prefix = "python/sglang/kernels/"
    for line in (vendor / "SHA256SUMS").read_text().splitlines():
        if line.startswith("#"):
            continue
        digest, name = line.split("  ", 1)
        if name.startswith(prefix + "aot/") or name.startswith(
                (prefix + "jit/include/", prefix + "jit/csrc/", prefix + "kda_kernels/csrc/")):
            relative = name[len(prefix):]
            if relative.endswith(".py"):
                continue
        elif name in ("common_ops.txt", "LICENSE"):
            relative = name
        else:
            continue
        if ".." in Path(relative).parts or Path(relative).is_absolute() or relative in inventory:
            raise ValueError(f"invalid source path {relative}")
        content = (vendor / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"native kernel source hash mismatch: {name}")
        inventory[relative] = digest
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != content:
            path.write_bytes(content)
    for name in ("common_ops.txt", "LICENSE", "aot/LICENSE", "aot/THIRDPARTYNOTICES.txt"):
        if name not in inventory:
            raise ValueError(f"missing native source inventory entry: {name}")
    # Discard removed headers only from our own previous export.
    previous = output / "sources.json"
    if previous.is_file():
        for name in read_spec(output, previous.name).keys() - inventory.keys():
            path = output / name
            if path.resolve().is_relative_to(output.resolve()) and path.is_file():
                path.unlink()
    write(previous, json.dumps(inventory, sort_keys=True, indent=2) + "\n")


def verify_sources(directory):
    """Check a standalone export against the same pin as the bundled inputs."""
    pin = Path(__file__).resolve().parents[2] / "kernels/native/sources.sha256"
    if hashlib.sha256((directory / "sources.json").read_bytes()).hexdigest() != pin.read_text().strip():
        raise ValueError(f"unrecognized native source inventory: {directory}")
    inventory = read_spec(directory, "sources.json")
    files = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlink in native source directory: {path}")
        if path.is_file():
            files.add(path.relative_to(directory).as_posix())
    if files != set(inventory) | {"sources.json"}:
        raise ValueError(f"incomplete or unexpected native source files: {directory}")
    for name, digest in inventory.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"native kernel source hash mismatch: {name}")


def registry(source):
    if source.get("format_version") == 2 and source.get("kernel_abi") == ABI:
        return source
    if source.get("format_version") != 1:
        raise ValueError("unsupported model registry")
    fields = ("architecture", "capability", "native_status", "aot_manifest_id", "aot_manifest_ids")
    return dict(format_version=2, kernel_abi=ABI,
                entries=[{k: row[k] for k in fields if k in row} for row in source["entries"]])


def native_call(row):
    row = row.copy()
    if row["abi_kind"] == "tvm_ffi_safe_call":
        row["abi_kind"] = "native_cpp"
        if not all(name.startswith("__tvm_ffi_") for name in row["entrypoints"]):
            raise ValueError(f"unrecognized module entrypoints: {row['entrypoints']}")
        row["entrypoints"] = ["qvac_grid_call_" + name.removeprefix("__tvm_ffi_")
                              for name in row["entrypoints"]]
        if "symbol" in row:
            row["symbol"] = row["entrypoints"][0]
            row["argument_layout"] = ["Context", "const Value*", "size_t", "Value*"]
            row["selectors"] = {k: ("native_cpp" if v == "tvm_ffi" else v)
                                for k, v in row["selectors"].items()}
    return row


def kernel(row):
    row = native_call(row)
    row["semantic_operation"] = row["semantic_operation"].removeprefix("sgl_kernel_jit_")
    if row["abi_kind"] != "c10_dispatcher":
        return row
    for old, new, library, replacement in (
            ("sgl_kernel::", COMMON, "libsgl_kernel_common_ops_", "libqvac_grid_common_ops_"),
            ("sgl_fa3::", FA3, "libsgl_fa3_", "libqvac_grid_fa3_")):
        if not row["file"].startswith(library):
            continue
        if not all(name.startswith(old) for name in row["entrypoints"]):
            raise ValueError(f"inconsistent dispatcher namespace for {row['file']}")
        row["file"] = replacement + row["file"][len(library):]
        row["entrypoints"] = [new + name[len(old):] for name in row["entrypoints"]]
        row["symbol"] = row["entrypoints"][0]
        row["semantic_operation"] = row["symbol"].replace("::", "_")
        row["selectors"] = dict(row["selectors"])
        for key, value in row["selectors"].items():
            if isinstance(value, str):
                row["selectors"][key] = value.replace(library, replacement).replace(
                    old.removesuffix("::"), new.removesuffix("::"))
    return row


def manifest(source):
    if source.get("format_version") == 5 and source.get("kernel_abi") == ABI:
        return source
    if source.get("format_version") != 4:
        raise ValueError("native package import requires a production v4 template")
    # Keep the origin for the policy data recorded together with this
    # template. Compatibility is determined by kernel_abi, never this tag.
    result = {k: source[k] for k in ("architectures", "target", "manifest_id", "data_files",
                                    "triton_runtime_compile", "flashinfer_modules") if k in source}
    result.update(format_version=5, kernel_abi=ABI, data_revision=source["upstream_sglang_commit"],
                  kernels=[kernel(row) for row in source["kernels"]])
    if "flashinfer_modules" in result:
        result["flashinfer_modules"] = [native_call(row) for row in result["flashinfer_modules"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--vendor", type=Path)
    inputs.add_argument("--sources", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--registry-output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.vendor) != bool(args.output):
        parser.error("--vendor and --output must be used together")
    if args.vendor:
        export_sources(args.vendor, args.output)
    verify_sources(args.sources or args.output)
    models = registry(read_spec(args.registry.parent, args.registry.name))
    write(args.registry_output, json.dumps(models, indent=2) + "\n")


if __name__ == "__main__":
    main()
