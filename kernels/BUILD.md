# How the kernel packages are built

Follow the [build guide](../docs/BUILD.md) for the toolchain. The server
target builds its own worker, GPU packages and registry.

```bash
cmake --preset release-sm90
cmake --build --preset release-sm90 --target qvac_grid_server
ctest --test-dir build-release-sm90 -R '^qvac_grid_native_linkage$' -V
```

## Audit native kernel coverage

After building the server, run the following check on the build host.
It needs `nm` and Python and runs without a GPU.

```bash
ctest --test-dir build-release-sm90 -R '^qvac_grid_native_coverage$' -V
```

The check compares each package's FlashInfer entries with
[the SM90 dispatch table](specs/sm90/flashinfer.json) and symbols in the
runtime archive. It fails on unresolved linked symbols or missing required
bindings. Read `build-release-sm90/native-coverage.json` for the other
missing bindings by package, explicit errors and potential callers of
unsupported dispatchers. A call site may require a particular flag, dtype
or shape. Static searches can miss indirect calls and cannot establish
whether a particular model runs. Use [the HTTP smoke matrix](../tools/benchmark/README.md#native-http-smoke-matrix)
to exercise a deployed configuration.

## Pinned inputs

[Source pins](../cmake/QvacGridDependencies.cmake) and the
[CUDA source extractor](../docker/kernel_sources.py) specify the external
archives and digests. The [vendored code](../third_party/README.md) supplies
licensed C++ and CUDA inputs including the NGRAM corpus. Grid verifies the native source inventory and individual file hashes.
Package compatibility uses Grid's kernel ABI. The manifest records file
sizes and SHA-256 digests for integrity checks. An SGLang checkout is optional for comparisons. The build uses LibTorch's DLPack declarations.

## Kernel families

| Input | Build result |
|---|---|
| `kernels/native/common` and `kernels/native/sm90` | Linked CUDA kernels and launchers |
| `kernels/specs/sm90` | Generated model profiles, shape dispatch, device tuning, DeepGEMM and Humming instantiations |
| `kernels/specs/kernel_modules.json` | Native shared libraries exporting `qvac_grid_call_*` |
| `kernels/build/common_ops` and `kernels/build/flash_ops` | LibTorch dispatchers under `qvac_grid::` and `qvac_grid_fa3::` |
| `kernels/build/flashmla` | FlashMLA implementation for the selected target. The SM90 build generates a host adapter for grouped verification schedules, includes its digest in provenance and compiles the original CUDA kernels. |

[Binding generation](../tools/aot/native_bindings.py) translates the
upstream source annotations to native C++ in the build tree. No TVM-FFI
headers, library or loader are needed. The generator leaves the original
source files intact. [Kernel specifications](specs/README.md) describe
model and device extensions.

## Packages

The `artifacts` target produces modules and receipts in `<build>/aot/sm90/`.
The `qvac_grid_packages` target uses the recorded templates from
`kernels/packages/sm90/`. The [importer](../tools/aot/native_package.py)
maps them to v5 and converts the model registry to v2. Both identify
`qvac_grid.cuda.v2`. Older template fields such as `triton_runtime_compile`
are retained as metadata. They cannot enable a compiler in the server.

[Assembly](../tools/aot/build_package.py) verifies the ABI, receipts and
entry points before copying files. The target owns the collective dispatch
table in `kernels/specs/sm90/custom_all_reduce_v2.json`. Its bytes must match
the recorded hash. Libraries used by multiple packages live under
`artifacts/sm90/_shared/<sha256>/`. Preserve the entire directory layout
when [installing](../docs/DISTRIBUTION.md).

## Reproducible builds

Use a fresh build directory and identical sources, toolkit, compiler and
flags. A change to a source, build path or toolchain can change a binary
hash. The packager writes the new SHA-256 and size into the output manifest.
Use its `--require-identical` option only against hashes recorded from
the same build inputs. Historical reference templates identify their
original artifacts and may differ from native binaries.

## At runtime

The runtime checks package integrity, target and ABI. The worker selects
its linked model profile and resolves the required functions before CUDA
graph capture. A missing native implementation raises an error. Reference
DSL recipes and traces remain available to offline tools.

## Per-GPU autotune tables

Packages target an SM architecture, but FlashInfer tactics also depend on
the GPU model and libraries. `tuning.json` may contain `tables`, each
holding `_metadata`, `_source`, `flashinfer`, `flashinfer_trtllm_moe` and
`triton`. Device-independent geometry and provenance stay outside
`tables`; so do `triton` rows that hold for every GPU of the target, which
apply together with the selected table's rows (a key both list must have
the same config). A single table at the root is also supported. An
unstamped table that holds only Triton launch parameters needs no CUDA
environment probe.

`AutotuneTable` selects exactly one table that matches every local GPU. It
compares the GPU name, the LibTorch CUDA runtime version, the loaded
cuBLASLt version and the build's pinned FlashInfer release; a saved `"*"`
matches anything, and a field the stamp does not record is not compared
(except the GPU name). An ambiguous table, FlashInfer tactics without a
stamp, and mixed GPU models across local ranks fail before replay, with a
message that lists the devices and the rejected tables. So does a missing
table, unless the file has root `triton` rows: then the GPU keeps those, and
the first FlashInfer tactic lookup fails with that message instead, so a
path that replays no FlashInfer tactic (the BF16 path of `sm90/qwen3_5`)
runs on every GPU of the target.

Record the tuning cache from an SGLang reference run on the target GPU, at
the build's commit and with the build's toolchain, then normalize the cache
and import it into a package:

```bash
python3 tools/upstream_reference/normalize_autotune.py \
  --flashinfer "$CACHE" --output normalized.json
python3 tools/aot/clone_autotune_package.py --package "$PACKAGE" \
  --flashinfer "$CACHE" --triton "$TRITON_CACHE" --output "$NEW_PACKAGE"
```

SGLang keeps a separate cache per TP size and per worker (the draft worker's
directory key adds its quantization) and one file per rank. For a package
that serves several TP sizes or a speculative draft, merge the post-startup
files of all reference runs into one cache first:

```bash
python3 tools/upstream_reference/merge_flashinfer_caches.py \
  --flashinfer "$TP1_TARGET" "$TP1_DRAFT" "$TP2_TARGET_RANK0" ... \
  --output "$CACHE"
```

The inputs must carry the same `_metadata` stamp, and an entry present in
several inputs must select the same runner and tactic; otherwise the merge
fails and names the key. Separately tuned runs of one model (other layouts,
or a run that tunes shapes the reference servers do not reach) can time a
shape again and pick another winner. `--first-wins` merges such runs in the
given order: a shape keeps the first input's winner, compared without the
winning runner, and `--conflicts FILE` lists the dropped winners. The SM103
tables were merged this way, with `--compact` (one-line output), in the order
of their `provenance.flashinfer_autotune.sources`, which reproduces the cache
SHA-256 each table records. The merged file is an ordinary FlashInfer cache:
import it as above, and seed it into a reference server's cache directories
to record references that bind to its SHA-256.

Normalization keeps the complete FlashInfer `_metadata` and records the
input cache SHA-256 in `_source.flashinfer_cache_sha256`, also with `--moe`.
Import rejects another FlashInfer release, keeps the selected runners and
all device-local MoE operation keys, and updates the manifest hash and
size. It never borrows another GPU's MoE plan indices. A cache without an
MoE operation the package selects is rejected;
`--allow-missing-moe-tactics` imports it anyway, and that operation runs
its default tactic. Omit `--output` for
an in-place update. `--legacy-gpu NAME` identifies the GPU of a table that
does not record one; it cannot supply missing library provenance. Without
it, an unstamped table that holds only Triton launch parameters becomes the
root `triton` rows, shared by every GPU, and an observed Triton result that
contradicts one is rejected. `--runner OP=RUNNER` selects the runner of an
operation the package has no FlashInfer rows for yet.

When importing a shared tuning cache, the existing package's `op`/`runner`
records select the backend. A cache can hold several runners for the same
matrix dimensions, including tuple-valued CuTe tactics alongside scalar
CUTLASS tactics. The importer keeps the selected runners (one operation
may select several, such as the CuTe DSL MXFP8 GEMM and its warp split-K
variant, which upstream tunes against each other), records unused
cache runners in provenance and leaves the input cache unchanged. It rejects
absent runners, ambiguous keys and tactic representations the package ABI
does not support. This does not filter the tuning candidates.

Record references with `probe_upstream.py --autotune-cache "$CACHE"`.
Stamped greedy references live under `<target>/<GPU>/probe-greedy.json`,
with spaces in GPU names replaced by underscores. Explicit probe file paths
also work; a missing per-GPU reference skips the smoke test. Tables and
references recorded at another commit or with another toolchain do not
validate a package.

Check the stamp's `cublas_version` before importing. FlashInfer reads it by
opening the unversioned `libcublas.so`, which on a host with another CUDA
toolkit in the `ldconfig` cache is that toolkit's library, not the one
LibTorch loads; the server then rejects the table. Record with a directory
of unversioned links to the venv's `nvidia/cu13/lib/libcublas{,Lt}.so.13`
first on `LD_LIBRARY_PATH`. Retuning on the same GPU can change winners
between near-equal tactics, so record the greedy reference from the imported
cache. Speculative warmup can add larger target buckets and draft LM-head
rows to the process-wide tuner: freeze and import the complete cache before
recording ordinary and speculative references. The reference server can also
add a `_generation` marker when it first loads a merged cache. Record and
import the actual post-startup file, compare all normalized choices with the
seed, and bind the reference to that file's SHA-256.
