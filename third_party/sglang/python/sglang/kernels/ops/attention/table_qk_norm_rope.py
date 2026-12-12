# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/table_qk_norm_rope.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl
from sglang.kernels.numerics import cuda_rsqrtf
from sglang.kernels.numerics import mul_rn_f32


@triton.jit
def _table_qk_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    axis_map_ptr,
    pos_stride,
    row_stride,
    q_size,
    NHQ: tl.constexpr,
    NH: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    MATCH_CUDA: tl.constexpr,
    BF16_TABLE: tl.constexpr,
    MROPE: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEADS_PER_PROGRAM + tl.arange(0, HEADS_PER_PROGRAM)

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)[None, :]
    d_ar = tl.arange(0, D)[None, :]
    if MROPE:
        axis = tl.load(axis_map_ptr + half_ar)
        pos = tl.load(pos_ptr + axis * pos_stride + t).to(tl.int64)
    else:
        pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * D + half_ar)
    sin = tl.load(cos_sin_ptr + pos * D + HALF + half_ar)

    is_q = (heads < NHQ)[:, None]
    # Equal to heads * D, but that form changes Triton's codegen and breaks bit-exactness.
    col0 = tl.where(heads < NHQ, heads * D, q_size + (heads - NHQ) * D).to(tl.int64)
    row = (qkv_ptr + t * row_stride + col0)[:, None]
    mask = (heads < NH)[:, None]

    if MATCH_CUDA:
        lane = tl.arange(0, 32)[None, :]
        part = tl.full((HEADS_PER_PROGRAM, 32), 0, tl.float32)
        for i in tl.static_range(D // 32):
            x = tl.load(row + lane * (D // 32) + i, mask=mask, other=0)
            x = x.to(tl.float32)
            part = tl.fma(x, x, part)
        inv = cuda_rsqrtf(tl.fma(tl.sum(part, 1), 1.0 / D, EPS))[:, None]
    else:
        x = tl.load(row + d_ar, mask=mask, other=0).to(tl.float32)
        ms = tl.sum(x * x, 1) / D
        inv = (1.0 / tl.sqrt(ms + EPS))[:, None]
    w1 = tl.where(
        is_q, tl.load(q_weight_ptr + half_ar), tl.load(k_weight_ptr + half_ar)
    ).to(tl.float32)
    w2 = tl.where(
        is_q,
        tl.load(q_weight_ptr + HALF + half_ar),
        tl.load(k_weight_ptr + HALF + half_ar),
    ).to(tl.float32)
    x1 = tl.load(row + half_ar, mask=mask, other=0).to(tl.float32) * inv * w1
    x2 = tl.load(row + HALF + half_ar, mask=mask, other=0).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16)
    x2 = x2.to(tl.bfloat16)
    if not BF16_TABLE:
        x1 = x1.to(tl.float32)
        x2 = x2.to(tl.float32)
        cos = cos.to(tl.float32)
        sin = sin.to(tl.float32)
    if MATCH_CUDA and not BF16_TABLE:
        o1 = tl.fma(x1, cos, -mul_rn_f32(x2, sin))
        o2 = tl.fma(x2, cos, mul_rn_f32(x1, sin))
    else:
        # A BF16 table uses triton_mrope_fused's expression, so its codegen matches.
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
    tl.store(row + half_ar, o1.to(tl.bfloat16), mask=mask)
    tl.store(row + HALF + half_ar, o2.to(tl.bfloat16), mask=mask)
