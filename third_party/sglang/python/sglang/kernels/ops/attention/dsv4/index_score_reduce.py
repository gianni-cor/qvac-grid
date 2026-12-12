# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/dsv4/index_score_reduce.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _head_product(
    scores,
    weights,
    row,
    columns,
    head: tl.constexpr,
    width,
    score_row,
    score_head,
    score_col: tl.constexpr,
    weight_row: tl.constexpr,
    weight_head: tl.constexpr,
):
    value = tl.load(
        scores + row * score_row + head * score_head + columns * score_col,
        columns < width,
        0,
    ).to(tl.float32)
    weight = tl.load(weights + row * weight_row + head * weight_head).to(tl.float32)
    return (tl.maximum(value, 0.0) * weight).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _reduce_32_heads(
    scores,
    weights,
    output,
    width,
    score_row,
    score_head,
    score_col: tl.constexpr,
    weight_row: tl.constexpr,
    weight_head: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block + tl.arange(0, block)
    acc0 = tl.full((block,), 0.0, tl.float32)
    acc1 = tl.full((block,), 0.0, tl.float32)
    acc2 = tl.full((block,), 0.0, tl.float32)
    acc3 = tl.full((block,), 0.0, tl.float32)
    # Four interleaved accumulators match Torch Reduce.cuh (vt0=4) exactly.
    for group in tl.static_range(8):
        acc0 = acc0 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
        acc1 = acc1 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4 + 1,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
        acc2 = acc2 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4 + 2,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
        acc3 = acc3 + _head_product(
            scores,
            weights,
            row,
            columns,
            group * 4 + 3,
            width,
            score_row,
            score_head,
            score_col,
            weight_row,
            weight_head,
        )
    result = ((acc0 + acc1) + acc2) + acc3
    result = result.to(tl.bfloat16).to(tl.float32)
    tl.store(output + row * width + columns, result, columns < width)
