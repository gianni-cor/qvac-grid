# Third-party notices for the packaged kernels

The native server links CUDA implementations and loads verified Grid
packages. The source inventory includes reference implementations whose
original licenses and notices are retained.

The kernel binaries of the packages a build makes (`<build>/artifacts/`,
from the templates in `kernels/packages/`; none is committed) are compiled from, or
are, the third-party software below. The [SGLang subset](../third_party/README.md) is in the
repository. Other archives are fetched at configure time. The vendor tool
and `patches/` record the source changes. License texts are
in `licenses/`. `LICENSE_INVENTORY.md` lists the licenses of every single
`.so` and `.cubin` the reference templates list. The native package
importer renames dispatcher libraries as described below.

## Binaries by origin

The package templates under `kernels/packages/` select binaries built from
the projects below. `LICENSE_INVENTORY.md` is the generated source of truth
for the current package names, GPU targets, binary counts and per-file licenses;
the table here describes the source families without duplicating those counts.

| Binaries (packages) | Built from | License | License text |
|---|---|---|---|
| `libqvac_grid_common_ops_<arch>.so` | SGLang `python/sglang/kernels/aot`, FlashInfer `norm.cu`, CUTLASS templates, LibTorch headers | Apache-2.0, Apache-2.0, BSD-3-Clause, BSD-3-Clause | `sglang.txt`, `sglang-kernel-THIRDPARTYNOTICES.txt`, `flashinfer.txt`, `flashinfer-NOTICE.txt`, `cutlass.txt`, `pytorch.txt` |
| `libqvac_grid_fa3_<arch>.so` (historical P: `libsgl_kernel_flash_ops_<arch>.so`) | sgl-flash-attn `4d03021a` (historical P: sgl-attn `141fa063`), SGLang registration, CUTLASS, LibTorch headers | BSD-3-Clause, Apache-2.0, BSD-3-Clause, BSD-3-Clause | `flash-attention.txt`, `sglang.txt`, `cutlass.txt`, `pytorch.txt` |
| Grid modules derived from SGLang JIT sources (including QSA indexer, hyperconnection, KV-cache store, per-token-group quantization, activation and speculative tree) | SGLang `python/sglang/kernels/jit` with native Grid bindings | Apache-2.0 | `sglang.txt`, `apache-tvm-ffi.txt`, `apache-tvm-ffi-NOTICE.txt` |
| CPU NGRAM trie, suffix automaton and asynchronous corpus | SGLang `python/sglang/kernels/jit/csrc/ngram_corpus`, compiled directly without its FFI binding | Apache-2.0 | `sglang.txt` |
| — of which the Marlin modules | IST-DASLab Marlin, modified by Neural Magic and SGLang | Apache-2.0 | `marlin.txt` |
| — of which `dpsk_v4_topk_v2` | also adapted from vLLM and FlashInfer top-k | Apache-2.0 | `vllm.txt`, `flashinfer.txt` |
| — of which `kda_sm120_fp8_skinny_gemm` (SM120 `qwen3_5`) | also CUTLASS | BSD-3-Clause | `cutlass.txt` |
| `libqvac_grid_flashmla_<arch>_aot.so` | sgl-project/FlashMLA (fork of deepseek-ai/FlashMLA), SGLang registration, CUTLASS, LibTorch headers | MIT, Apache-2.0, BSD-3-Clause, BSD-3-Clause | `flashmla.txt`, `sglang.txt`, `cutlass.txt`, `flash-attention.txt`, `pytorch.txt` |

Grid compiles selected CUDA sources from FlashInfer 0.7.4
(`flashinfer.txt`, `flashinfer-NOTICE.txt`, `cutlass.txt` and
`sglang-kernel-THIRDPARTYNOTICES.txt` for TensorRT-LLM).
The build image modifies the extracted release with the
patches in `patches/flashinfer-python`, so the TRT-LLM MoE modules compile
from patched sources: `0001` backports FlashInfer 0.7.6's warp-per-token
finalize kernel (`finalizeKernelWarpPerToken`), `0002` adds a warp-per-row
DeepSeek FP8 activation kernel and `0003` backports 0.7.6's persistent one
(`activationDeepSeekKernelPersistent128`), all in
`trtllm_fused_moe_dev_kernel.cu`. `0004` backports 0.7.6's routing
permutation and activation launch waits: `trtllm_fused_moe_dev_kernel.cu`,
the routing sources (`trtllm_fused_moe_routing_common.cu`, `_custom.cuh`,
`_deepseek.cu`, `_llama4.cu`) and the headers `RoutingKernel.cuh` and
`RoutingCustomPolicy.cuh`. All four keep FlashInfer's Apache-2.0 headers.

Grid instantiates DeepGEMM kernels at build time from
sgl-deep-gemm 0.2.8 headers, a fork of deepseek-ai/DeepGEMM that bundles
CUTLASS/CuTe (`sgl-deep-gemm.txt`, `deepgemm.txt`, `cutlass.txt`).

Humming MoE kernels use the humming-kernels 0.1.18 release (vllm-project/humming, Apache-2.0,
`humming.txt`). The server's launcher (src/layers/moe/humming_launcher.cpp) is
ported from that release's csrc/launcher. The SM90a native build
compiles the same release's CUDA headers and links them into Grid. Its C++
configuration and MMA code adapt the release's config and kernel modules.
The H100 tuning data records interval and tile choices from that release.
Include the Humming license when distributing these executables.

SGLang, FlashInfer, FlashMLA, DeepGEMM and the other projects are the work of
their respective authors. qvac-grid is not affiliated with or endorsed by
these projects or by NVIDIA.

Reference tools include adaptations from SGLang, flash-linear-attention,
causal-conv1d, vLLM, XGrammar, FlashInfer and FlashAttention. Their license
texts and compiler notices for Triton, TileLang and Apache TVM remain in
`licenses/`. The native server does not load their Python DSL toolchains.

The grouped MoE finalize kernel adapts SGLang's post-reorder weighted sum,
licensed under Apache-2.0. It rounds the local routed partial to BF16 and
adds the shared expert shard before storing each child row.
[Source and modifications](licenses/sglang-moe-finalize-NOTICE.txt)

The V4.1 fused dense prefill scorer adapts SGLang's `_candidate_matmul`
and `_reduce_32_heads` at the pinned revision. QVAC Grid groups queries and
performs the reduction in registers.
[Source attribution](licenses/sglang-indexer-NOTICE.txt) and
[Apache-2.0 license](licenses/sglang.txt).

The Qwen4Exp split-K QSA sparse decode adapts the selected-column validity
rule of SGLang's `_fa2_valid_counts` and `_compact_kv` and the gated store of
`_fused_sigmoid_mul_kernel` at the pinned revision. QVAC Grid reads the
selected K/V in place, splits the selection and merges with the gate in one
pass.
[Source attribution](licenses/sglang-qsa-sparse-decode-NOTICE.txt) and
[Apache-2.0 license](licenses/sglang.txt).

## Code the SGLang kernels adapted from other projects

Individual SGLang sources name further origins in their headers. SGLang's
`THIRDPARTYNOTICES.txt` covers FlashInfer, TensorRT-LLM, DeepGEMM and
flash-attention; the others are:

| Project | License | License text | Where |
|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | `llama.cpp.txt` | Full upstream overrides only: `csrc/quantization/gguf/` |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | `vllm.txt` | `common_ops`: `csrc/allreduce/`, `memory/weak_ref_tensor.cpp`; JIT `topk_v2`; Triton `causal_conv1d_triton` and its CUDA port `planar_causal_conv`, the v0.34.0 sparse-index logits upcast and the v0.35.0 hyperconnection up projection and gate mix (`hyperconnection_up_mix.py`) |
| [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) | BSD-3-Clause | `causal-conv1d.txt` | `common_ops`: `csrc/mamba/`; Triton `causal_conv1d_triton` and its CUDA port `planar_causal_conv` |
| [DeepEP](https://github.com/deepseek-ai/DeepEP) | MIT | `DeepEP.txt` | `common_ops`: `csrc/elementwise/utils.cuh`, `gemm/per_token_group_quant_8bit_v2.cu`; JIT `per_token_group_quant_8bit_v2` |
| [DeepSelect](https://github.com/deepseek-ai/DeepSelect) | MIT | `deepselect.txt` | JIT `deep_select_topk_*` (`jit/csrc/deep_select/vendor/`, with its Kerutils subset), `dpsk_v4_topk_bf16_small` (adapted) |
| [TileLang](https://github.com/tile-ai/tilelang) | MIT | `tilelang.txt` | `common_ops`: `csrc/elementwise/topk.cu` |
| [flash-attention](https://github.com/Dao-AILab/flash-attention) | BSD-3-Clause | `flash-attention.txt` | FlashMLA sm90 helpers and dense FP8 extension |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | MIT | `flash-linear-attention.txt` | Triton `kernels/ops/attention/fla/` |
| [IST-DASLab Marlin](https://github.com/IST-DASLab/marlin) | Apache-2.0 | `marlin.txt` | JIT `gemm/marlin/` |
| [xgrammar](https://github.com/mlc-ai/xgrammar) | Apache-2.0 | `xgrammar.txt` | Triton `grammar/bitmask_ops` |

## Build-only tools

The V4.1 CPU image processor mirrors Pillow 13.0.0's bicubic resampling
algorithm (`src/libImaging/Resample.c`), including its fixed-point rounding.
Pillow's MIT-CMU license is retained in `licenses/pillow.txt`.
Source: https://github.com/python-pillow/Pillow/tree/13.0.0.

The build uses the CUDA toolkit and LibTorch. The native bindings use
LibTorch's DLPack declarations. No TVM-FFI headers or shared libraries
are required.

## Server install attribution

The kernel inventory above does not cover every file in a server installation.
When `QVAC_GRID_XGRAMMAR_ROOT` is set, `cmake --install` also installs
`libxgrammar_bindings.so`. XGrammar 0.2.7 is Apache-2.0
(`licenses/xgrammar.txt`, `licenses/xgrammar-NOTICE.txt`); it embeds picojson
under BSD-2-Clause (`licenses/picojson.txt`). That copyright notice, license
and disclaimer must accompany redistribution of the shared library.
All `licenses/*.txt` files are installed under
`share/qvac-grid/kernels/licenses/`, alongside these notices. Consumers
packaging the server must retain that directory and the installed `NOTICE`.

The dependency versions in `NOTICE` describe the reference environment pinned
in `docker/requirements-build.txt` and `cmake/QvacGridDependencies.cmake`.
Host-provided libraries may differ; a distributor must inventory and include
the licenses of the libraries actually bundled in its final package.
