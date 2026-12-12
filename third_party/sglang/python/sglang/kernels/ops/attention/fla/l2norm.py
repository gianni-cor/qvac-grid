# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Generated from SGLang sglang/kernels/ops/attention/fla/l2norm.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"])
def l2norm_fwd_kernel(
    x,
    y,
    eps,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_x = (o_t[:, None] < T) & (o_d[None, :] < D)
    p_x = x + o_t[:, None] * D + o_d[None, :]
    p_y = y + o_t[:, None] * D + o_d[None, :]
    b_x = tl.load(p_x, mask=m_x, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_x)


@triton.jit(do_not_specialize=["T"])
def gdn_prefill_qkv_prepare_kernel(
    q,
    k,
    v,
    q_out,
    k_out,
    v_out,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_t,
    k_stride_h,
    k_stride_d,
    v_stride_t,
    v_stride_h,
    v_stride_d,
    T,
    H_QK: tl.constexpr,
    H_V: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    """Materialize strided Q/K/V into token-major tensors in one launch."""
    token_block = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1)

    o_t = token_block * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_x = (o_t[:, None] < T) & (o_d[None, :] < D)
    if head_idx < H_QK:
        # Match l2norm_fwd_kernel's block layout so the BF16 reduction tree is
        # unchanged for strided inputs.
        q_block = (
            q
            + head_idx * q_stride_h
            + o_t[:, None] * q_stride_t
            + o_d[None, :] * q_stride_d
        )
        k_block = (
            k
            + head_idx * k_stride_h
            + o_t[:, None] * k_stride_t
            + o_d[None, :] * k_stride_d
        )
        q_values = tl.load(q_block, mask=m_x, other=0.0).to(tl.float32)
        k_values = tl.load(k_block, mask=m_x, other=0.0).to(tl.float32)
        q_output_block = q_out + head_idx * D + o_t[:, None] * (H_QK * D) + o_d[None, :]
        k_output_block = k_out + head_idx * D + o_t[:, None] * (H_QK * D) + o_d[None, :]
        tl.store(
            q_output_block,
            q_values.to(q_output_block.dtype.element_ty),
            mask=m_x,
        )
        tl.store(
            k_output_block,
            k_values.to(k_output_block.dtype.element_ty),
            mask=m_x,
        )
    else:
        value_head = head_idx - H_QK
        v_block = (
            v
            + value_head * v_stride_h
            + o_t[:, None] * v_stride_t
            + o_d[None, :] * v_stride_d
        )
        v_values = tl.load(v_block, mask=m_x, other=0.0)
        v_output_block = (
            v_out + value_head * D + o_t[:, None] * (H_V * D) + o_d[None, :]
        )
        tl.store(v_output_block, v_values, mask=m_x)
