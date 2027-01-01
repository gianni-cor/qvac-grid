"""Ensure a stale cache cannot reactivate the old Grid build."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def reject(setting, message):
    with tempfile.TemporaryDirectory() as output:
        run = subprocess.run([sys.argv[1], "-S", ROOT, "-B", output, "-D" + setting],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode == 0 or message not in run.stdout:
            raise AssertionError(f"Expected rejection of {setting} with {message}: {run.stdout}")


for key in ("NATIVE_CUDA", "NATIVE_MOE_CUDA", "NATIVE_PACKAGES", "BUILD_AOT_KERNELS"):
    reject(f"QVAC_GRID_{key}=OFF", "no longer supported")
reject("QVAC_GRID_PACKAGE_DIR=old", "QVAC_GRID_PACKAGE_DIR was removed")
reject("QVAC_GRID_CUDA_ARCH=999a", "No native CUDA implementation")

presets = json.loads((ROOT / "CMakePresets.json").read_text())
for preset in presets["configurePresets"]:
    options = preset.get("cacheVariables", {})
    if "QVAC_GRID_CUDA_ARCH" in options:
        target = "sm" + options["QVAC_GRID_CUDA_ARCH"].removesuffix("a")
        assert (ROOT / "kernels/native" / target / "build.cmake").is_file()
for line in (ROOT / "docker/requirements-build.lock").read_text().splitlines():
    name = line.split("==")[0].lower().replace("_", "-")
    assert not name.startswith(("apache-tvm", "tvm-ffi", "sglang", "sgl-")), name
