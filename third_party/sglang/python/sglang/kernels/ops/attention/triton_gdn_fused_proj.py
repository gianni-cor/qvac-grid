# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/triton_gdn_fused_proj.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl
from sglang.kernels.ops.attention.linear.fused_gdn_gating import _gdn_gating_values


@triton.jit
def fused_qkvzba_split_reshape_cat_contiguous_kernel(
    mixed_qkv,
    z,
    b,
    a,
    mixed_qkvz,
    mixed_ba,
    qkvz_row_stride,
    ba_row_stride,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
    V_POW2: tl.constexpr,
):
    i_bs, i_qk = tl.program_id(0), tl.program_id(1)

    V_PER_GROUP: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK

    # ── Input dimensions (contiguous layout) ──
    TOTAL_Q: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_K: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_V: tl.constexpr = NUM_HEADS_V * HEAD_V

    # ── Output dimensions ──
    QKV_DIM_T: tl.constexpr = TOTAL_Q + TOTAL_K + TOTAL_V

    # ── Read from contiguous input ──
    # q for head group i_qk: in the all_q region, offset i_qk * HEAD_QK
    blk_q_ptr = (
        mixed_qkvz + i_bs * qkvz_row_stride + i_qk * HEAD_QK + tl.arange(0, HEAD_QK)
    )
    # k for head group i_qk: in the all_k region
    blk_k_ptr = (
        mixed_qkvz
        + i_bs * qkvz_row_stride
        + TOTAL_Q
        + i_qk * HEAD_QK
        + tl.arange(0, HEAD_QK)
    )
    # Base offsets of the v/z regions for head group i_qk. tl.arange only
    # accepts power-of-two extents, so non-power-of-two group sizes (e.g. the
    # v/k head ratio 3 of the dense 27B hybrids) walk the group one
    # HEAD_V-sized head at a time; power-of-two groups keep the single wide
    # vector access. V_POW2 arrives as a wrapper-computed constexpr so the
    # dead branch is pruned before tl.arange validation.
    v_ld_base = (
        mixed_qkvz
        + i_bs * qkvz_row_stride
        + TOTAL_Q
        + TOTAL_K
        + i_qk * V_PER_GROUP * HEAD_V
    )
    z_ld_base = v_ld_base + TOTAL_V

    # ── Write to output (identical layout to the interleaved kernel) ──
    blk_q_st_ptr = mixed_qkv + i_bs * QKV_DIM_T + i_qk * HEAD_QK + tl.arange(0, HEAD_QK)
    blk_k_st_ptr = (
        mixed_qkv
        + i_bs * QKV_DIM_T
        + NUM_HEADS_QK * HEAD_QK
        + i_qk * HEAD_QK
        + tl.arange(0, HEAD_QK)
    )
    v_st_base = (
        mixed_qkv
        + i_bs * QKV_DIM_T
        + NUM_HEADS_QK * HEAD_QK * 2
        + i_qk * V_PER_GROUP * HEAD_V
    )
    z_st_base = z + i_bs * NUM_HEADS_V * HEAD_V + i_qk * V_PER_GROUP * HEAD_V

    tl.store(blk_q_st_ptr, tl.load(blk_q_ptr))
    tl.store(blk_k_st_ptr, tl.load(blk_k_ptr))
    if V_POW2:
        offs_group = tl.arange(0, V_PER_GROUP * HEAD_V)
        tl.store(v_st_base + offs_group, tl.load(v_ld_base + offs_group))
        tl.store(z_st_base + offs_group, tl.load(z_ld_base + offs_group))
    else:
        offs_head = tl.arange(0, HEAD_V)
        for i in tl.static_range(V_PER_GROUP):
            tl.store(
                v_st_base + i * HEAD_V + offs_head,
                tl.load(v_ld_base + i * HEAD_V + offs_head),
            )
            tl.store(
                z_st_base + i * HEAD_V + offs_head,
                tl.load(z_ld_base + i * HEAD_V + offs_head),
            )

    # ── b and a from contiguous [all_b | all_a] ──
    for i in tl.static_range(V_PER_GROUP):
        blk_b_ptr = mixed_ba + i_bs * ba_row_stride + i_qk * V_PER_GROUP + i
        blk_b_st_ptr = b + i_bs * NUM_HEADS_V + i_qk * V_PER_GROUP + i
        tl.store(blk_b_st_ptr, tl.load(blk_b_ptr))

    for i in tl.static_range(V_PER_GROUP):
        blk_a_ptr = (
            mixed_ba + i_bs * ba_row_stride + NUM_HEADS_V + i_qk * V_PER_GROUP + i
        )
        blk_a_st_ptr = a + i_bs * NUM_HEADS_V + i_qk * V_PER_GROUP + i
        tl.store(blk_a_st_ptr, tl.load(blk_a_ptr))


@triton.jit
def _fused_qkvzba_causal_conv1d_update_contiguous_kernel(
    mixed_qkv,
    z,
    b,
    a,
    mixed_qkvz,
    mixed_ba,
    conv_state,
    conv_weight,
    conv_bias,
    conv_state_indices,
    stride_qkvz_batch: tl.constexpr,
    stride_qkvz_dim: tl.constexpr,
    stride_ba_batch: tl.constexpr,
    stride_ba_dim: tl.constexpr,
    stride_state_batch: tl.constexpr,
    stride_state_dim: tl.constexpr,
    stride_state_pos: tl.constexpr,
    stride_weight_dim: tl.constexpr,
    stride_weight_width: tl.constexpr,
    stride_state_indices: tl.constexpr,
    QKV_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    NUM_STATE_SLOTS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    dim_idx = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    qkv_mask = dim_idx < QKV_DIM

    x = tl.load(
        mixed_qkvz + batch_idx * stride_qkvz_batch + dim_idx * stride_qkvz_dim,
        mask=qkv_mask,
        other=0.0,
    )

    state_slot = tl.load(conv_state_indices + batch_idx * stride_state_indices).to(
        tl.int64
    )
    # Treat every out-of-range index as padding so stale replay metadata cannot
    # turn an indexed state update into an OOB access.
    valid_slot = (
        (state_slot != PAD_SLOT_ID) & (state_slot >= 0) & (state_slot < NUM_STATE_SLOTS)
    )
    state_base = (
        conv_state + state_slot * stride_state_batch + dim_idx * stride_state_dim
    )

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(conv_bias + dim_idx, mask=qkv_mask, other=0.0).to(tl.float32)

    # Match the deployed direct-Triton update exactly. Its effective decode
    # state length is width-1 even when the physical cache tensor is wider.
    for pos in tl.static_range(KERNEL_WIDTH - 1):
        state_value = tl.load(
            state_base + pos * stride_state_pos,
            mask=qkv_mask & valid_slot,
            other=0.0,
        )
        weight_value = tl.load(
            conv_weight + dim_idx * stride_weight_dim + pos * stride_weight_width,
            mask=qkv_mask,
            other=0.0,
        )
        # Do not force an FP32 multiply here. This expression deliberately
        # retains the operand types/order of causal_conv1d_triton.py.
        acc += state_value * weight_value

    last_weight = tl.load(
        conv_weight
        + dim_idx * stride_weight_dim
        + (KERNEL_WIDTH - 1) * stride_weight_width,
        mask=qkv_mask,
        other=0.0,
    )
    acc += x * last_weight
    if SILU_ACTIVATION:
        conv_out = acc / (1.0 + tl.exp(-acc))
    else:
        conv_out = acc

    # The legacy kernel leaves padded rows' input unchanged.
    conv_out = tl.where(valid_slot, conv_out, x)
    tl.store(
        mixed_qkv + batch_idx * QKV_DIM + dim_idx,
        conv_out,
        mask=qkv_mask,
    )

    # The direct-Triton wrapper sets effective state_len=width-1 for decode.
    for pos in tl.static_range(KERNEL_WIDTH - 2):
        next_value = tl.load(
            state_base + (pos + 1) * stride_state_pos,
            mask=qkv_mask & valid_slot,
            other=0.0,
        )
        tl.store(
            state_base + pos * stride_state_pos,
            next_value,
            mask=qkv_mask & valid_slot,
        )
    tl.store(
        state_base + (KERNEL_WIDTH - 2) * stride_state_pos,
        x,
        mask=qkv_mask & valid_slot,
    )

    # The first feature lanes also materialize the smaller downstream tensors.
    z_mask = dim_idx < V_DIM
    z_value = tl.load(
        mixed_qkvz
        + batch_idx * stride_qkvz_batch
        + (QKV_DIM + dim_idx) * stride_qkvz_dim,
        mask=z_mask,
        other=0.0,
    )
    tl.store(z + batch_idx * V_DIM + dim_idx, z_value, mask=z_mask)

    gate_mask = dim_idx < NUM_V_HEADS
    b_value = tl.load(
        mixed_ba + batch_idx * stride_ba_batch + dim_idx * stride_ba_dim,
        mask=gate_mask,
        other=0.0,
    )
    a_value = tl.load(
        mixed_ba
        + batch_idx * stride_ba_batch
        + (NUM_V_HEADS + dim_idx) * stride_ba_dim,
        mask=gate_mask,
        other=0.0,
    )
    tl.store(b + batch_idx * NUM_V_HEADS + dim_idx, b_value, mask=gate_mask)
    tl.store(a + batch_idx * NUM_V_HEADS + dim_idx, a_value, mask=gate_mask)


@triton.jit
def fused_qkv_split_gdn_prefill_kernel(
    q,
    k,
    v,
    mixed_qkv,
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    token_indices,
    STRIDE_A_T: tl.constexpr,
    STRIDE_A_H: tl.constexpr,
    STRIDE_B_T: tl.constexpr,
    STRIDE_B_H: tl.constexpr,
    STRIDE_A_LOG: tl.constexpr,
    STRIDE_DT_BIAS: tl.constexpr,
    MIXED_QKV_STRIDE_T: tl.constexpr,
    MIXED_QKV_STRIDE_D: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_Q: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NORMALIZE_QK: tl.constexpr,
    BLOCK_Q_HEADS: tl.constexpr,
    BLOCK_K_HEADS: tl.constexpr,
    BLOCK_HEAD_Q: tl.constexpr,
    BLOCK_HEAD_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    FUSE_GATING: tl.constexpr,
    BLOCK_GATE_HEADS: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE).to(tl.int64)

    q_dim: tl.constexpr = NUM_Q_HEADS * HEAD_Q
    k_dim: tl.constexpr = NUM_K_HEADS * HEAD_K
    v_dim: tl.constexpr = NUM_V_HEADS * HEAD_V
    qk_dim: tl.constexpr = q_dim + k_dim
    qkv_dim: tl.constexpr = qk_dim + v_dim

    if NORMALIZE_QK:
        q_heads = tl.arange(0, BLOCK_Q_HEADS)[:, None]
        q_cols = tl.arange(0, BLOCK_HEAD_Q)[None, :]
        q_offsets = (q_heads * HEAD_Q + q_cols).to(tl.int64)
        q_mask = (q_heads < NUM_Q_HEADS) & (q_cols < HEAD_Q)
        q_values = tl.load(
            mixed_qkv + i_t * MIXED_QKV_STRIDE_T + q_offsets * MIXED_QKV_STRIDE_D,
            mask=q_mask,
            other=0,
        ).to(tl.float32)
        q_norm = tl.sqrt(tl.sum(q_values * q_values, 1) + 1e-6)[:, None]
        # Match both arithmetic paths in FLA's l2norm_fwd.
        if HEAD_Q <= 512:
            q_values = q_values / q_norm
        else:
            q_values = q_values * (1 / q_norm)
        tl.store(
            q + i_t * q_dim + q_offsets, q_values.to(q.dtype.element_ty), mask=q_mask
        )

        k_heads = tl.arange(0, BLOCK_K_HEADS)[:, None]
        k_cols = tl.arange(0, BLOCK_HEAD_K)[None, :]
        k_offsets = (k_heads * HEAD_K + k_cols).to(tl.int64)
        k_mask = (k_heads < NUM_K_HEADS) & (k_cols < HEAD_K)
        k_values = tl.load(
            mixed_qkv
            + i_t * MIXED_QKV_STRIDE_T
            + (q_dim + k_offsets) * MIXED_QKV_STRIDE_D,
            mask=k_mask,
            other=0,
        ).to(tl.float32)
        k_norm = tl.sqrt(tl.sum(k_values * k_values, 1) + 1e-6)[:, None]
        if HEAD_K <= 512:
            k_values = k_values / k_norm
        else:
            k_values = k_values * (1 / k_norm)
        tl.store(
            k + i_t * k_dim + k_offsets, k_values.to(k.dtype.element_ty), mask=k_mask
        )
        v_offsets = tl.arange(0, BLOCK_V).to(tl.int64)
        v_mask = v_offsets < v_dim
        v_values = tl.load(
            mixed_qkv
            + i_t * MIXED_QKV_STRIDE_T
            + (qk_dim + v_offsets) * MIXED_QKV_STRIDE_D,
            mask=v_mask,
            other=0,
        )
        tl.store(v + i_t * v_dim + v_offsets, v_values, mask=v_mask)
    else:
        mask = offsets < qkv_dim
        values = tl.load(
            mixed_qkv + i_t * MIXED_QKV_STRIDE_T + offsets * MIXED_QKV_STRIDE_D,
            mask=mask,
        )

        q_mask = offsets < q_dim
        tl.store(q + i_t * q_dim + offsets, values, mask=q_mask)

        k_offsets = offsets - q_dim
        k_mask = (offsets >= q_dim) & (offsets < qk_dim)
        tl.store(k + i_t * k_dim + k_offsets, values, mask=k_mask)

        v_offsets = offsets - qk_dim
        v_mask = (offsets >= qk_dim) & (offsets < qkv_dim)
        tl.store(v + i_t * v_dim + v_offsets, values, mask=v_mask)

    if FUSE_GATING:
        source_token = tl.load(token_indices + i_t).to(tl.int64)
        gate_heads = tl.arange(0, BLOCK_GATE_HEADS).to(tl.int64)
        gate_mask = gate_heads < NUM_V_HEADS
        gate_a = tl.load(
            a + source_token * STRIDE_A_T + gate_heads * STRIDE_A_H,
            mask=gate_mask,
            other=0,
        )
        gate_b = tl.load(
            b + source_token * STRIDE_B_T + gate_heads * STRIDE_B_H,
            mask=gate_mask,
            other=0,
        )
        gate_A_log = tl.load(A_log + gate_heads * STRIDE_A_LOG, mask=gate_mask, other=0)
        gate_bias = tl.load(
            dt_bias + gate_heads * STRIDE_DT_BIAS, mask=gate_mask, other=0
        )
        gate_g, gate_beta = _gdn_gating_values(
            gate_A_log, gate_a, gate_b, gate_bias, 1.0, 20.0
        )
        tl.store(g + i_t * NUM_V_HEADS + gate_heads, gate_g, mask=gate_mask)
        # Standalone gating rounds sigmoid to b's dtype before the FP32 store.
        tl.store(
            beta_output + i_t * NUM_V_HEADS + gate_heads,
            gate_beta.to(b.dtype.element_ty),
            mask=gate_mask,
        )
