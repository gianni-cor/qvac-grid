# FlashInfer SM90 GDN source subset

The files under `include/` are the 19 transitive FlashInfer headers used by
`prefill_kernel_delta_rule_sm90.cuh` from
[FlashInfer e8d31317](https://github.com/flashinfer-ai/flashinfer/tree/e8d31317bedb4efd52559a2234f4cb9e83428cb9/include/flashinfer/flat).
The upstream C++ implementation predates the [move to CuTe DSL](https://github.com/flashinfer-ai/flashinfer/pull/3477).
The build instantiates the CUDA templates in `kernels/native/sm90/native_gdn.cu`.
It uses the CUTLASS headers already supplied by the Grid toolchain.

Grid changed two headers, both marked at the top of the file.

* `prefill/prefill_kernel_delta_rule_sm90.cuh` passes the context-parallel
  setting and checkpoint offsets to the main loop.
* `hopper/collective/flat_collective_tma_warpspecialized_delta_rule.hpp`
  follows FlashInfer 0.7.4's multiplication order, BF16 rounding and last-tile
  masking. Checkpoint writes use complete token intervals and preserve the
  interval across chunk boundaries.

Grid's `kernels/native/sm90/native_context.cu` implements the transfer, local state
and state propagation calculations from the [FlashInfer 0.7.4 SM90 context
parallel implementation](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_cp_sm90.py).
For each chunk it computes the matrices M and N such that the incoming state
S becomes S M + N. This supplies starting states for parallel prefill.
The loader reuses the same workspace across serialized layers.

The FlashInfer code is licensed under [Apache-2.0](LICENSE).
See [FlashInfer's notice](../../kernels/licenses/flashinfer-NOTICE.txt)
and [CUTLASS's license](../../kernels/licenses/cutlass.txt).
`SHA256SUMS` covers the files in this checkout, including the two modified
headers. To verify the inventory, run `sha256sum -c SHA256SUMS` here.
