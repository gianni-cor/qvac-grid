# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/embeddings/vocab_parallel_embedding.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _vocab_parallel_embedding_kernel(
    input_ptr,
    weight_ptr,
    out_ptr,
    # The scalar params are tl.constexpr on purpose: it lets the compiler fold
    # the vocab-window comparisons into a single range check (measured ~5%
    # faster at large token counts), and each embedding layer has one fixed
    # (hidden_dim, stride, shard-window) tuple, so the specialization costs one
    # compile per layer at warmup.
    hidden_dim: tl.constexpr,
    weight_stride0: tl.constexpr,
    org_vocab_start_index: tl.constexpr,
    org_vocab_end_index: tl.constexpr,
    num_org_vocab_padding: tl.constexpr,
    added_vocab_start_index: tl.constexpr,
    added_vocab_end_index: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden_dim

    token = tl.load(input_ptr + row).to(tl.int64)
    org_vocab_mask = (token >= org_vocab_start_index) & (token < org_vocab_end_index)
    added_vocab_mask = (token >= added_vocab_start_index) & (
        token < added_vocab_end_index
    )
    valid = org_vocab_mask | added_vocab_mask

    added_offset = (
        added_vocab_start_index
        - (org_vocab_end_index - org_vocab_start_index)
        - num_org_vocab_padding
    )
    local_id = tl.where(
        org_vocab_mask, token - org_vocab_start_index, token - added_offset
    )
    local_id = tl.where(valid, local_id, 0)
    vals = tl.load(
        weight_ptr + local_id * weight_stride0 + cols,
        mask=col_mask & valid,
        other=0.0,
    )
    tl.store(out_ptr + row * hidden_dim + cols, vals, mask=col_mask)
