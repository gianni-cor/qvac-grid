# Distributing QVAC Grid

Ship the server, rank worker, native packages, registry and model defaults
from one build. The supported target is SM90a. Serving requires no Python
environment, compile sidecar, source checkout or writable kernel cache.

The server checks the Grid kernel ABI in the v2 registry and v5 package
manifests. Each package lists its file hashes and a data revision shared with
its versioned policy files. Rebuild older packages and the registry together
before upgrading the server. No SGLang checkout is required.

## Install the server

After [provisioning the toolchain](BUILD.md), run

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
cmake --install build-release-sm90 --prefix "$PWD/install"
```

| Installed path | Contents |
|---|---|
| `bin/` | Server and rank worker |
| `lib/qvac-grid/sm90/` | Model packages, shared modules and verified data |
| `lib/qvac-grid/registry/` | Native v2 model registry |
| `lib/qvac-grid/model_defaults/` | Model and device defaults |
| `share/qvac-grid/` | License and notices, including kernel attribution |

Keep the directory layout, including `_shared/`. Use a clean prefix to
avoid retaining binaries from another build. Example for four H100s

```bash
PREFIX="$PWD/install"
CUDA_DISABLE_PTX_JIT=1 "$PREFIX/bin/qvac_grid_server" \
  --artifacts "$PREFIX/lib/qvac-grid/sm90" \
  --model /path/to/GLM-5.3-Flash-NVFP4 --tp-size 4 --disable-radix-cache --speculative-algorithm none --port 30000
```

### Linked and loaded libraries

The deployment needs compatible CUDA, LibTorch, NCCL and system shared
libraries. The installer copies the configured XGrammar library. Check
the library search path on the deployment host with `ldd` on both
executables. Check native exports and dynamic dependencies with binutils

```bash
python3 tests/kernels/native_linkage_test.py "$PREFIX/lib/qvac-grid/sm90" \
  "$PREFIX/bin/qvac_grid_server" "$PREFIX/bin/qvac_grid_rank_worker"
```

## Kernel families

[Kernel build inputs](../kernels/BUILD.md) describe the linked operators
and loadable modules. The server requires v5 packages built for its GPU
and the Grid native ABI. Missing kernel coverage requires a new build.
Keep the [licenses and notices](../kernels/THIRD_PARTY_NOTICES.md) with
every distribution.
