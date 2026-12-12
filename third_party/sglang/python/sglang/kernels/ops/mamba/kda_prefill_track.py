# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/mamba/kda_prefill_track.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _kda_track_conv_window_kernel(
    conv_pool,  # [slots, STATE_LEN, dim]
    x,  # [tokens, dim] raw pre-conv input
    track_mode,  # [rows] int32
    track_conv_start,  # [rows] int32, first token row of the window (unclamped)
    track_dst,  # [rows] int64 physical track slot
    num_tokens,  # [1] int32 logical tokens of the batch
    stride_pool_slot,
    stride_pool_row,
    stride_x_token,
    dim,
    STATE_LEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    r = tl.program_id(0)
    mode = tl.load(track_mode + r)
    if mode == 0:
        return
    dst = tl.load(track_dst + r).to(tl.int64)
    start = tl.load(track_conv_start + r)
    total = tl.load(num_tokens)
    offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < dim
    for j in tl.static_range(STATE_LEN):
        # Same clamp as the eager index list: clamp(0, total - 1).
        t = tl.minimum(tl.maximum(start + j, 0), total - 1).to(tl.int64)
        val = tl.load(x + t * stride_x_token + offs, mask=mask)
        tl.store(
            conv_pool + dst * stride_pool_slot + j * stride_pool_row + offs,
            val.to(conv_pool.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _kda_track_ssm_kernel(
    ssm_pool,  # [slots, ...] per-slot contiguous
    h_track,  # [rows, ...] fp32 chunk-boundary snapshots
    track_mode,  # [rows] int32
    track_dst,  # [rows] int64 physical track slot
    cache_indices,  # [rows] physical cache slot of the row
    stride_ssm_slot,
    stride_h_row,
    numel,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    mode = tl.load(track_mode + r)
    if mode == 0:
        return
    dst = tl.load(track_dst + r).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    if mode == 1:
        src = tl.load(cache_indices + r).to(tl.int64)
        val = tl.load(ssm_pool + src * stride_ssm_slot + offs, mask=mask)
    else:
        val = tl.load(h_track + r.to(tl.int64) * stride_h_row + offs, mask=mask).to(
            ssm_pool.dtype.element_ty
        )
    tl.store(
        ssm_pool + dst * stride_ssm_slot + offs,
        val,
        mask=mask,
    )
