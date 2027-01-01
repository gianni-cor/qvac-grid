# Kernel source subsets

The [native MoE build](../docs/BUILD.md#experimental-native-moe-build-for-h100)
uses [native/](native/) directly. This directory contains the pinned C++ and
CUDA subset derived from SGLang, the license, third-party notices and a
hash inventory. It contains no Python modules. The legacy tree links its
four corresponding source directories here so both builds use one copy.
Native builds also work with the legacy tree absent.

Legacy package builds and the compile sidecar use [sglang/](sglang/) from this
checkout. The first line of [SHA256SUMS](sglang/SHA256SUMS) records the
[upstream project](https://github.com/sgl-project/sglang) and revision.
CMake checks that revision against `QVAC_GRID_DEP_SGLANG_COMMIT` and
verifies the selected files before use. The normal build does not download
the SGLang archive. FlashMLA, sgl-flash-attn, FlashInfer, CUTLASS and the
Python wheels still have separate installation or download steps.

After updating the vendored inputs, review the exported files and
update `kernels/native/sources.sha256` with the SHA-256 of the resulting
`sources.json`. Check the recorded collective dispatch table against the
updated generator before changing its package record.

## Contents and changes

- [common_ops.txt](sglang/common_ops.txt) lists the SGLang translation units.
  The registration file retains the schemas and implementations used by
  `kernels/specs/c10_libraries.json` and six KV transfer operators selected
  dynamically by `MHAOps`. RMSNorm and Gemma RMSNorm link to FlashInfer.
  A selected compilation unit can still contain unrelated helper functions.
- TVM-FFI modules use the union of the production targets' CUDA inputs.
  The importer follows local includes, including those from first-party
  wrappers. The CPU n-gram corpus uses its own pinned C++ sources.
- The importer applies the SGLang patches listed in
  `cmake/QvacGridDependencies.cmake` in a temporary staging tree. It extracts
  only the Triton and TileLang definitions requested by the kernel spec,
  with their helpers, constants and imports. It then verifies that the
  sidecar generates byte-identical modules from the subset and the patched
  upstream files.
- Other selected Python files support all-reduce tuning, Torch Inductor
  and CuTe DSL. Vision FA4 uses a small CUDA-only package initializer,
  the upstream CUDA device queries, a PDL adapter and a process-local
  JIT cache. The outer sidecar still owns persistent caching.

Use a separate full upstream checkout for reference benchmarks and tools
that import the SGLang server. For an experimental full-source build, use
a separate build directory with `FETCHCONTENT_SOURCE_DIR_SGLANG` pointing
to a pristine disposable tree. CMake patches that tree in place.
An explicit dependency profile also selects the full-source workflow.

## Refreshing the subset

Start with a local upstream Git checkout at the pinned commit. When
changing the pin, update the archive checksum for full-source builds,
the patches, specs, templates and reference data together. From the Grid
repository root, choose a new output directory and run

```sh
python3 tools/aot/vendor_sglang.py /path/to/sglang --output build-review/sglang --split-native
diff -ru third_party/native build-review/native
diff -ru third_party/sglang build-review/sglang
```

Review the file list, local includes, modifications and upstream notices.
Replace `third_party/sglang` and `third_party/native` together with the reviewed
directories. Preserve the relative links and refresh the source pin with
`sha256sum third_party/native/sources.json | cut -d " " -f1 > kernels/native/sources.sha256`.
Run `python3 tests/kernels/vendor_sglang_test.py` and the package template
tests. Rebuild the release targets and run the [GPU and model validation
steps](../docs/BUILD.md) before refreshing validated package hashes.
The importer resolves literal includes. New macro-generated includes or
dynamic Python imports require explicit review.

## Attribution

The selected sources retain the [SGLang license](sglang/LICENSE),
[AOT license](sglang/python/sglang/kernels/aot/LICENSE) and
[third-party notices](sglang/python/sglang/kernels/aot/THIRDPARTYNOTICES.txt).
DeepSelect carries its [MIT license](sglang/python/sglang/kernels/jit/csrc/deep_select/vendor/LICENSE).
The FA4 subtree retains its [BSD license](sglang/python/sglang/kernels/ops/attention/flash_attn/cute/LICENSE)
and [authors](sglang/python/sglang/kernels/ops/attention/flash_attn/cute/AUTHORS).
See also [NOTICE](../NOTICE) and [kernel attributions](../kernels/THIRD_PARTY_NOTICES.md).
