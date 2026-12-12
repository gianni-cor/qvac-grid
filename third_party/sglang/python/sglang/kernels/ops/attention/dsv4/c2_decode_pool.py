# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/dsv4/c2_decode_pool.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _c2_decode_pool_kernel(
    kv_ptr,  # [n, D] fp32
    score_ptr,  # [n, D] fp32
    pos_ptr,  # [n] int64
    raw_out_loc_ptr,  # [n] int32/int64
    out_loc_ptr,  # [n] int32/int64
    req_ptr,  # [n] int64
    state_kv_ptr,  # [R, D] fp32, in/out
    state_score_ptr,  # [R, D] fp32, in/out
    pooled_ptr,  # [n, D] fp32, out
    group_pos_ptr,  # [n] int64, out
    slots_ptr,  # [n] int64, out
    pad_row,
    RING_SIZE: tl.constexpr,
    STATE_KV_STRIDE: tl.constexpr,
    STATE_SCORE_STRIDE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)

    pos = tl.load(pos_ptr + row)
    raw_loc = tl.load(raw_out_loc_ptr + row)
    out_loc = tl.load(out_loc_ptr + row)
    req = tl.load(req_ptr + row)

    # Raw location 0 is the padded-graph-row sentinel, and its req_pool_idx 0 may
    # be a live request, so such a row's pair state goes to the spare row.
    odd = (pos % 2) == 1
    if RING_SIZE:
        r = tl.where(
            (raw_loc == 0) | (pos == 0),
            pad_row,
            req * RING_SIZE + (pos - 1) % RING_SIZE,
        )
    else:
        r = tl.where(raw_loc == 0, pad_row, req)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    kv = tl.load(kv_ptr + row * D + offs, mask=mask, other=0.0)
    score = tl.load(score_ptr + row * D + offs, mask=mask, other=0.0)
    p_kv = tl.load(state_kv_ptr + r * STATE_KV_STRIDE + offs, mask=mask, other=0.0)
    p_score = tl.load(
        state_score_ptr + r * STATE_SCORE_STRIDE + offs, mask=mask, other=0.0
    )

    if RING_SIZE:
        # Each live request has one decode row. Pad rows never modify the ring.
        write_row = req * RING_SIZE + pos % RING_SIZE
        tl.store(
            state_kv_ptr + write_row * STATE_KV_STRIDE + offs,
            kv,
            mask=mask & (raw_loc != 0),
        )
        tl.store(
            state_score_ptr + write_row * STATE_SCORE_STRIDE + offs,
            score,
            mask=mask & (raw_loc != 0),
        )
    else:
        tl.store(
            state_kv_ptr + r * STATE_KV_STRIDE + offs,
            tl.where(odd, p_kv, kv),
            mask=mask,
        )
        tl.store(
            state_score_ptr + r * STATE_SCORE_STRIDE + offs,
            tl.where(odd, p_score, score),
            mask=mask,
        )

    # libdevice.exp, not tl.exp: the approximate exponential changes the latent.
    m = tl.maximum(p_score, score)
    e0 = libdevice.exp(p_score - m)
    e1 = libdevice.exp(score - m)
    denom = e0 + e1
    # The + 0.0 below prevents FMA contraction: torch rounds both products first.
    # tl.div_rn matches torch division; Triton's / is an approximate reciprocal on CUDA.
    t0 = p_kv * tl.div_rn(e0, denom)
    t1 = kv * tl.div_rn(e1, denom)
    t0 = t0 + 0.0
    t1 = t1 + 0.0
    pooled = t0 + t1
    tl.store(pooled_ptr + row * D + offs, pooled, mask=mask)

    # One program per row, so these are written exactly once each; no guard.
    tl.store(group_pos_ptr + row, tl.where(odd, pos - 1, pos))
    tl.store(slots_ptr + row, tl.where(out_loc >= 0, out_loc, 0))
