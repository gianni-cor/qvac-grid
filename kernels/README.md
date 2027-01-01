# Kernel build inputs

Build the server with the [native CUDA preset](../docs/BUILD.md).
The [package guide](BUILD.md) describes the build stages and [the specs
guide](specs/README.md) explains how to add a model profile or GPU tuning.

| Path | Purpose |
|---|---|
| `native/common/` | Shared CUDA operators |
| `native/<target>/` | Architecture-specific implementations and build rules |
| `specs/<target>/` | Model shapes, dispatch tables and device overrides |
| `specs/kernel_modules.json` | Shared module instantiations |
| `csrc/qvac_grid/` | First-party wrappers and kernels |
| `build/` | CMake subprojects for dispatcher libraries and FlashMLA |
| `packages/<target>/` | Recorded package templates and policy data |
| `licenses/` | Third-party licenses and notices |

## Source inputs

The [native source inventory](../third_party/README.md) records licensed
CUDA and C++ inputs. CMake verifies the inventory and fetches other pinned
source archives. [The build image](../docker/build.Dockerfile) extracts
the pinned DeepGEMM, Humming and FlashInfer inputs. The server links
native implementations. Python recipes, alternative target templates and
upstream reference tools are available for offline comparisons.

## Selecting an alternative kernel

Keep model-specific shapes under `specs/<target>/models/` and measured
GPU overrides under `specs/<target>/devices/`. Follow the correctness,
performance and attribution requirements in [AGENTS.md](../AGENTS.md).
Update [third-party notices](THIRD_PARTY_NOTICES.md) with source changes.
