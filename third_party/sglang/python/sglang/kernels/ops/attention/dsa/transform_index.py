# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/dsa/transform_index.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import torch
import triton
import triton.language as tl


@triton.jit
def prepare_trtllm_nope_sparse_metadata_kernel(
    page_table_ptr: torch.Tensor,
    topk_lens_ptr: torch.Tensor,
    row_stride: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_TOPK)
    valid = offsets < TOPK
    indices = tl.load(
        page_table_ptr + row * row_stride + offsets,
        mask=valid,
        other=-1,
    )
    topk_len = tl.sum((valid & (indices >= 0)).to(tl.int32), axis=0)

    # TRTLLM-GEN's native H512 dynamic sparse kernel produces NaNs for an
    # empty row. CUDA-graph padding rows are never consumed, so point them at
    # a valid dummy token and run a one-element attention instead.
    is_empty = topk_len == 0
    tl.store(page_table_ptr + row * row_stride, 0, mask=is_empty)
    tl.store(topk_lens_ptr + row, tl.maximum(topk_len, 1))
