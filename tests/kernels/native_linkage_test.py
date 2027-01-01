"""Reject legacy runtime dependencies and missing native module exports."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def check(binary, symbols=()):
    dynamic = subprocess.check_output(["readelf", "-d", binary], text=True)
    table = subprocess.check_output(["nm", "-D", binary], text=True)
    if "tvm_ffi" in dynamic or any(s in table for s in ("__tvm_ffi_", "TVMFFI", "tvm3ffi")):
        raise RuntimeError(f"{binary} still depends on TVM-FFI")
    for line in dynamic.splitlines():
        if "(NEEDED)" in line and any(name in line.lower() for name in ("sglang", "sgl_kernel", "sgl_fa3")):
            raise RuntimeError(f"{binary} still links an external SGLang library: {line}")
    exports = {fields[-1] for line in table.splitlines()
               if len(fields := line.split()) >= 3 and fields[-2] in ("T", "W")}
    missing = set(symbols) - exports
    if missing:
        raise RuntimeError(f"{binary} missing exports {sorted(missing)}")


def main():
    root, *programs = map(Path, sys.argv[1:])
    manifests = sorted(root.glob("*/manifest.json"))
    if not manifests or not all(p.is_file() for p in programs) or not all(
            shutil.which(tool) for tool in ("nm", "readelf")):
        print("Build the server, worker and packages and install binutils to test linkage")
        return 77
    for program in programs:
        check(program)
    libraries = {}
    for manifest in manifests:
        for record in json.loads(manifest.read_text())["kernels"]:
            if not record["file"].endswith(".so"):
                continue
            directory = root / "_shared" / record["sha256"] if record.get("shared") else manifest.parent
            symbols = libraries.setdefault(directory / record["file"], set())
            if record["abi_kind"] == "native_cpp":
                symbols.update(record["entrypoints"])
    if not any(libraries.values()):
        raise RuntimeError("no packaged native C++ modules found")
    for library, symbols in libraries.items():
        check(library, symbols)
    print(f"Checked {len(programs)} programs and {len(libraries)} packaged libraries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
