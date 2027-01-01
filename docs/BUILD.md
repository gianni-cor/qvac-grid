# Build guide

Grid builds its server, worker and kernel packages together. The supported
release target is SM90a (H100). Unsupported targets fail during configuration.
Docker and host provisioning use identical CMake commands and source inputs.
No GPU is needed to compile. Neither the build nor serving requires an
SGLang checkout, an SGLang package or TVM-FFI. See the [source inventory](../third_party/README.md)
for attribution.

For tests without CUDA or a checkpoint, skip to [local CI](#local-ci-and-parser-safety).

## Quick start: H100 with Docker

This example runs BF16 Qwen3.8-27B on two H100s. You need x86_64 Linux,
Docker, the NVIDIA Container Toolkit, a CUDA 13.0-compatible driver and
network access. Replace the checkpoint path with a directory containing
the config, tokenizer and safetensors.

Run these commands on the host.

```bash
git clone https://github.com/tetherto/qvac-grid.git
cd qvac-grid
docker build -f docker/build.Dockerfile -t qvac-grid-build .
docker run --rm -it --gpus all -p 127.0.0.1:30000:30000 \
  -v "$PWD:/src" -v "/absolute/path/to/Qwen3.8-27B:/model:ro" \
  -v qvac-grid-cache:/root/.cache -w /src qvac-grid-build bash
```

In the container, build the packages and server, then launch it.

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
CUDA_VISIBLE_DEVICES=0,1 \
./build-release-sm90/qvac_grid_server \
  --model /model --artifacts ./build-release-sm90/artifacts \
  --tp-size 2 --disable-model-defaults --disable-radix-cache \
  --attention-backend fa3 --linear-attn-prefill-backend flashinfer \
  --cuda-graph-backend-prefill disabled --cuda-graph-bs-decode 1 2 4 8 \
  --cuda-graph-max-bs-decode 8 --max-running-requests 8 \
  --mem-fraction-static 0.75 --max-total-tokens 16384 --context-length 8192 \
  --chunked-prefill-size 4096 --max-mamba-cache-size 48 --host 0.0.0.0 --port 30000
```

Once you see `QVAC Grid server listening`, send a request
from a second terminal on the host.

```bash
curl http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello!","sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

## Build

### 1. Toolchain

[`docker/build.Dockerfile`](../docker/build.Dockerfile) and its requirements
lock define the reference toolchain. Source dependencies fetched by CMake
are pinned in `cmake/QvacGridDependencies.cmake`.

| Needed | Where it comes from |
|---|---|
| CMake 3.22 or newer, Ninja, a C++20 compiler, git, patch | System packages |
| ZeroMQ with cppzmq, msgpack (C++), libunistring, PCRE2 | System packages: `libzmq3-dev cppzmq-dev libmsgpack-cxx-dev libunistring-dev libpcre2-dev` on Ubuntu 24.04; on 22.04 `libzmq3-dev` ships `zmq.hpp` and `libmsgpack-dev` the C++ headers |
| PNG and JPEG | System packages `libpng-dev libjpeg-turbo8-dev`; CMake's standard package-root overrides apply |
| BLAKE3 C library 1.8.2 | Fetched by CMake from the SHA-256-pinned BLAKE3 release archive |
| CUDA 13.0 toolkit | The image's base, or NVIDIA's installer |
| LibTorch, NCCL, XGrammar and native libraries | Python 3.12 distributions in `docker/requirements-build.lock`, installed with dependency resolution disabled |
| DeepGEMM 0.2.8, Humming 0.1.18, FlashInfer 0.7.4 | [Hash-verified C++ and CUDA inputs](../docker/kernel_sources.py) extracted directly from release archives |
| XGrammar C++ headers | The xgrammar 0.2.7 source archive (the wheel ships only the library) |

CMake verifies the [native source inventory](../third_party/README.md) in the repository
and downloads the other pinned source archives at configure time. For offline
builds, set `QVAC_GRID_DEP_MIRROR` to a mirror of the release archives, or
point CMake's `FETCHCONTENT_SOURCE_DIR_<NAME>` (for example
`FETCHCONTENT_SOURCE_DIR_BLAKE3`) at an extracted copy.

#### Docker image

Use the [quick start](#quick-start-h100-with-docker). Omit `--gpus all`
when only building. The server requires the native libraries at deployment.

#### Native setup

On Ubuntu 22.04 x86_64 with a CUDA 13 toolkit, follow
[native runner provisioning](#native-runner-provisioning) and source the
generated `env.sh`. On other Linux hosts, install the system packages
above and follow [the image recipe](../docker/build.Dockerfile). It
installs the locked libraries with `--require-hashes --no-deps`, runs
`python3.12 docker/kernel_sources.py /path/to/sources`, applies the
FlashInfer patches and stages XGrammar's headers. Point the preset at
the matching directories.

| Variable | Directory |
|---|---|
| `QVAC_GRID_CUDA_ROOT` | CUDA toolkit with nvcc and ptxas |
| `QVAC_GRID_LIBTORCH_ROOT` | LibTorch with `share/cmake` |
| `QVAC_GRID_NCCL_ROOT` | NCCL headers and libraries |
| `QVAC_GRID_XGRAMMAR_ROOT` | XGrammar headers and library |
| `QVAC_GRID_FLASHINFER_ROOT` | `sources/flashinfer` |
| `QVAC_GRID_DEEP_GEMM_ROOT` | `sources/deep_gemm` |
| `QVAC_GRID_HUMMING_ROOT` | `sources/humming` for H100 Humming kernels |

Set `TORCH_CUDA_ARCH_LIST=9.0a` for GPU-free builds. Make the CUDA,
LibTorch, NCCL and XGrammar shared libraries visible to the dynamic loader.

### 2. Kernels and server

Use a fresh build directory when migrating from older builds. The server
target builds its own worker, registry and kernel packages. An existing
package directory cannot replace this step.

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
```

The binaries and `artifacts/` are under `build-release-sm90/`. The
[package builder](../tools/aot/build_package.py) emits v5 manifests with
the `qvac_grid.cuda.v2` ABI and verifies native kernel receipts.
`ctest --test-dir build-release-sm90 -R qvac_grid_native_linkage -V`
checks shared-library dependencies and module exports with binutils.

CMake loads `kernels/native/<target>/build.cmake` for the selected package
target. The implementation currently covers `sm90`. Python runs [the generator](../tools/aot/native_specializations.py) at
configure time. It reads [the target specifications](../kernels/specs/README.md#experimental-native-cuda)
and writes the shared shape header, launch cases and plan metadata to `<build>/native-generated/`.
Changes to model, device and recipe JSON files trigger reconfiguration.
NVCC dependency files track changes in shared operator headers.

By default CMake selects all profiles in `kernels/specs/sm90/native.json`.
Profile names are relative to `kernels/specs/sm90/models/`. Matching
[device overrides](../kernels/specs/README.md#device-tuning) are included automatically.
Add `-DQVAC_GRID_NATIVE_PROFILES=glm.json` to build just the GLM
specializations, or `'-DQVAC_GRID_NATIVE_PROFILES=glm.json;deepseek.json'`
for two profiles. Native workers require the served architecture to appear
in a selected profile's `architectures` list. The regular AOT shared libraries
and model packages are still required.

For native MoE the generator builds a small C++20 host tool with the
configured C++ compiler. It uses the runtime's SM90 layout enumeration and
mHC split calculation. The build host must be able to run this tool. No
CUDA device or checkpoint is required at configure time. NVCC compiles
the generated DeepGEMM instantiations and FlashInfer translation units
directly. The pinned DeepGEMM layout header contains conflicting declarations
for shared memory. CMake isolates its FP32 transpose in the build tree.

Run `ctest --test-dir build-release-sm90 -R '^qvac_grid_native_deep_gemm$'`
with the selected SM90 packages under `$QVAC_GRID_TEST_ARTIFACTS/sm90`
(default `build-release-sm90/artifacts/sm90`). The native MoE test runs shared checks and the cases
for each selected profile. The Humming test exercises every linked plan
matching the current CUDA device name and SM count. It skips when no plan
matches.

GLM uses a 64-token CUDA KDA prefill for bounded gates and 128-wide
states. The recurrent path handles short batches, checkpoint tracking
and speculative verification. Test with radix caching disabled and the
DFlash2 draft checkpoint.

CMake writes build-local variants of the pinned Marlin and Humming
headers for ordered reductions. The original source trees stay intact.
Reconfigure when changing either header tree. If a reduction pattern no
longer matches, check the pinned source versions before rebuilding.

For either model on 132-SM H100 GPUs, set
`QVAC_GRID_HUMMING_ROOT` to a Humming 0.1.18 source directory containing
`include/humming/kernel/humming_ws.cuh` before configuring. Only its CUDA
headers are needed. GLM-5.3 Flash uses grouped Humming NVFP4 experts with
BF16 activations, 36 or 72 experts per rank, width 2048 and top-8 routing.
The checkpoint must have equal gate and up global scales per expert. The
H100 catalog selects Humming for routed experts and Marlin for dense FP4.
Use `--moe-runner-backend marlin` to select Marlin for routed experts.

For DeepSeek V4.1 Flash select `--moe-runner-backend humming_adaptive --ep-size 8`
with TP8. The native Humming build supports the two V4.1 projections for
the following configurations.

* Grouped experts use 48 experts per rank, width 2304 and top-6 routing.
* Indexed experts use 384 experts, widths 256 and 384 and top-6 routing.
* The DSpark draft uses 128 indexed experts, logical width 288, BF16
  activations, MXFP4 weights and top-3 routing.

The target model supports BF16 with NVFP4 and FP8 with MXFP4.

Unrecognized plans fail at load. Leaving the root empty omits the linked
Humming support and its test. Other GPU architectures and shard layouts
require separate tuning and validation.

#### Inventory of executed CUDA kernels

Use a separate diagnostic run with CUDA 13 CUPTI. Set `CUDA_HOME` to the
toolkit root and `CUPTI_LIB` to the absolute path of its CUPTI shared
library. The server and all workers must inherit the injection settings.

```bash
trace=$(mktemp -d)
c++ -O2 -shared -fPIC tools/benchmark/kernel_inventory.cpp \
  -I"$CUDA_HOME/include" "$CUPTI_LIB" -Wl,-rpath,"$(dirname "$CUPTI_LIB")" \
  -o "$trace/inventory.so"
CUDA_INJECTION64_PATH="$trace/inventory.so" QVAC_GRID_TRACE_DIR="$trace" \
  build-release-sm90/qvac_grid_server "${server_args[@]}"
```

Record the request window in nanoseconds on the server host with
`time.time_ns()`. After the workers exit, use
`python3 tools/benchmark/kernel_inventory.py "$trace" "$start_ns" "$end_ns" kernels.csv`.
The CSV groups launches by GPU, graph or eager execution, and CUDA symbol.
It includes launches starting in the half-open interval and rejects traces
with dropped records. Device durations can overlap. Measure request latency
and throughput separately with injection disabled.

### Video decoder library

For video, point CMake at the torchcodec 0.17.0 core and matching FFmpeg
development files. This example uses FFmpeg 8.

```bash
cmake --preset release-sm90 \
  -DQVAC_GRID_TORCHCODEC_CORE_LIBRARY=/path/to/libtorchcodec_core8.so \
  -DQVAC_GRID_FFMPEG_ROOT=/path/to/ffmpeg
cmake --build build-release-sm90 --target qvac_grid_video_decoder_probe
```

CMake builds `qvac_grid_torchcodec_ops` without linking Python. Supply
the library paths and SHA-256 hashes in the [video manifest](RUNNING.md#images-and-video).

### Tests

Build the default target to include all test executables. The CPU suite
needs no GPU. Tests with missing external inputs report a skip. See
[tests/README.md](../tests/README.md) for labels and fixtures.

```bash
cmake --build --preset release-sm90
ctest --test-dir build-release-sm90 -L cpu --output-on-failure
```

## Local CI and parser safety

The dependency-free CPU subset needs CMake 3.22 or newer, Ninja, a C++20
compiler and Python 3.10 or newer. The ASan/UBSan and fuzzing stages need
Clang with compiler-rt and libFuzzer. These stages need no checkpoint, CUDA,
Torch or network download.

```bash
python3 tools/ci/run.py
# Individual stages; repeated --stage selections always run in this order:
python3 tools/ci/run.py --stage fast --stage cpu
python3 tools/ci/run.py --stage safety --stage fuzz --fuzz-seconds 60
```

| Stage | Preset | What it runs |
|---|---|---|
| `fast` | `ci-cpu` | Python policy and evidence checks, packaging regressions and runner failure-contract tests |
| `cpu` | `ci-cpu` | Socket, event, intake, topology, process-exit and configuration checks |
| `safety` | `ci-safety` | HTTP framing, JSON/UTF-8 and registered reasoning and tool-stream regressions under ASan/UBSan |
| `fuzz` | `ci-safety` | Seed-corpus replay and three libFuzzer targets: HTTP framing, JSON helpers, and the registered reasoning and tool-call parsers |

The runner stops at the first failure, including skipped, disabled,
missing or unexpected tests. It checks the CTest inventory and JUnit
results and saves logs, commands and `summary.json` under
`build-ci-results/<UTC timestamp>/`. Use `--output` for a new destination
and `--jobs` for CPU parallelism (default 4). Concurrent runs need separate
build and source trees.

Fuzz inputs and crashes go to `build-ci-safety/fuzz-corpus` and
`build-ci-safety/fuzz-artifacts`. Run with socket and LeakSanitizer
permissions enabled. ASan checks host memory only. The full inference
suite and GPU checks run separately.

### GitHub Actions

[Grid tests](../.github/workflows/tests.yml) runs the four local stages
on pull requests, pushes to `main` and manual dispatch. Fork pull requests
need `fork-ci` approval before reaching the self-hosted runner. The extended
[fuzz and H100 workflows](../tools/ci/workflows) are drafts.

Set `QVAC_GRID_CI_ENV` to the provisioned `env.sh` path. For forks without
that variable, the workflow uses the lock-derived prefix below. To check
the workflows and reproduce the smoke run locally, run

```bash
actionlint -config-file .github/actionlint.yaml .github/workflows/*.yml tools/ci/workflows/*.yml
bash -n tools/ci/h100.sh
python3 tools/ci/run.py --jobs 4 --fuzz-seconds 10
```

### Native runner provisioning

On Ubuntu 22.04 x86_64, run the `system` phase as root for development
packages and LLVM 22, then the `toolchain` phase as the runner user for
Python, pinned dependencies, the FlashInfer patches and actionlint. Supply an
existing CUDA toolkit and a checkout the runner user can read.

```bash
RUNNER_USER=actions-runner
LOCK_HASH=$(sha256sum < docker/requirements-build.lock)
PROVISION_PREFIX=/opt/qvac-grid-toolchains/${LOCK_HASH:0:16}

sudo bash tools/ci/provision-native.sh system --prefix "$PROVISION_PREFIX"
sudo chown -R "$RUNNER_USER:$RUNNER_USER" "$PROVISION_PREFIX"
sudo -u "$RUNNER_USER" bash tools/ci/provision-native.sh toolchain \
  --prefix "$PROVISION_PREFIX" --cuda-root /usr/local/cuda --torch-arch 9.0a
source "$PROVISION_PREFIX/env.sh"
```

Use a new prefix when the lock changes. Jobs source `env.sh` explicitly.
Repeating the `toolchain` phase on an existing prefix reinstalls FlashInfer
and applies the current patches; `provenance/flashinfer-patches.sha256`
records them.
Keep the `provenance/` records with the deployment backup. To replay package
versions, pass `--apt-lock /path/to/apt-packages.lock` to `system` and
provide repositories that still carry those versions.

## Runtime boundary

The server loads compiled CUDA kernels with `CUDA_DISABLE_PTX_JIT=1`.
It never starts a compile sidecar. See [distribution](DISTRIBUTION.md).

## Model registry

The build converts `registry/models.json` to a v2 registry in
`<build>/artifacts/registry`. The CMake cache variable
`QVAC_GRID_MODEL_REGISTRY_FILE` selects another registry file regenerated
for the same revision.
