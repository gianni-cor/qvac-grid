# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


_EX2_APPROX_FTZ_F32 = tl.constexpr("ex2.approx.ftz.f32 $0, $1;")


_LG2_APPROX_FTZ_F32 = tl.constexpr("lg2.approx.ftz.f32 $0, $1;")


_UNARY_F32_REGISTERS = tl.constexpr("=f,f")


@triton.jit
def _ex2_approx_ftz_f32(x):
    return tl.inline_asm_elementwise(
        asm=_EX2_APPROX_FTZ_F32,
        constraints=_UNARY_F32_REGISTERS,
        args=(x,),
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _lg2_approx_ftz_f32(x):
    return tl.inline_asm_elementwise(
        asm=_LG2_APPROX_FTZ_F32,
        constraints=_UNARY_F32_REGISTERS,
        args=(x,),
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cutedsl_exp(x):
    return _ex2_approx_ftz_f32(x * 1.4426950408889634)


@triton.jit
def _cutedsl_qk_sum_squares(x, BK: tl.constexpr):
    """Lane-striped Q/K sum of squares, as FlashInfer's ``recurrent_kda`` CuTe
    DSL decode kernel reduces it: lane ``l`` owns the elements ``l + i * 32``
    and a 32-lane butterfly combines the lanes. Keeping both reduction
    dimensions explicit stops Triton from flattening K into a different
    reduction tree.
    """
    NS: tl.constexpr = BK // 32
    tl.static_assert(
        NS >= 1 and NS <= 4,
        "match_cutedsl_decode needs 32 <= BK <= 128 (head_k_dim <= 128)",
    )
    # The decode kernel accumulates its per-lane squares with packed f32x2 FMA,
    # so the even and odd i streams stay separate until both are complete. A
    # plain tl.sum(x * x) is mathematically equivalent, but can move a BF16
    # recurrent state across a rounding boundary after several verify steps.
    lane_values = tl.reshape(x, (NS, 32), can_reorder=False)
    row = tl.arange(0, NS)[:, None]
    even0 = tl.sum(tl.where(row == 0, lane_values, 0.0), axis=0)
    odd0 = tl.sum(tl.where(row == 1, lane_values, 0.0), axis=0)
    zeros = tl.zeros((32,), tl.float32)
    even_sum = tl.fma(even0, even0, zeros)
    odd_sum = tl.fma(odd0, odd0, zeros)
    if NS == 4:
        even1 = tl.sum(tl.where(row == 2, lane_values, 0.0), axis=0)
        odd1 = tl.sum(tl.where(row == 3, lane_values, 0.0), axis=0)
        even_sum = tl.fma(even1, even1, even_sum)
        odd_sum = tl.fma(odd1, odd1, odd_sum)
    lane_sum = even_sum + odd_sum
    return tl.sum(lane_sum, axis=0)


@triton.jit(do_not_specialize=["T"])
def fused_sigmoid_gating_delta_rule_update_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    lower_bound,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    stride_h0_source,
    cu_seqlens,
    # Parameters for target_verify support (unused for decode)
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    retrieve_parent_token_ptr,
    stride_retrieve_parent_token_seq: tl.constexpr,
    stride_retrieve_parent_token_token: tl.constexpr,
    # ================================================
    scale,
    T,
    stride_a,
    stride_q,
    stride_k,
    stride_v,
    stride_b,
    NP2_T: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_KDA: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    # Optional flags for target_verify support (default False for decode)
    DISABLE_STATE_UPDATE: tl.constexpr = False,
    CACHE_INTERMEDIATE_STATES: tl.constexpr = False,
    HAS_EAGLE_TREE_CUSTOM_ATTN_MASK: tl.constexpr = False,
    # ReplaySSM fused ring-write. Pointers stay None and CACHE_RING False for
    # decode / flag-off -> byte-identical. The gate ring layout follows IS_KDA
    # (see the store below).
    replayssm_rawv=None,
    replayssm_rawk=None,
    replayssm_g=None,
    replayssm_beta=None,
    stride_rawv_slot: tl.constexpr = 0,
    stride_rawk_slot: tl.constexpr = 0,
    stride_g_slot: tl.constexpr = 0,
    stride_beta_slot: tl.constexpr = 0,
    MAX_CACHE_LEN: tl.constexpr = 0,
    CACHE_RING: tl.constexpr = False,
    ring_indices=None,
    SEPARATE_RING_INDEX: tl.constexpr = False,
    SPLIT_N_HV_GRID: tl.constexpr = False,
    USE_GDC: tl.constexpr = False,
    MATCH_CUTEDSL_DECODE: tl.constexpr = False,
    ROUND_STATE_TO_BF16: tl.constexpr = False,
    # Lossless GDN tuple verify: cache per-position corrected values
    # u (=beta*(v - k^T h)), the l2-normed k and the decay g instead of full
    # [K,V] states. Per-layer shapes [slots, cache_steps, HV, {V,K,-}] (no
    # K x V product -> ~K x smaller). S_accept is replayed post-accept.
    u_states_buffer=None,
    k_states_buffer=None,
    g_states_buffer=None,
    CACHE_U_TUPLES: tl.constexpr = False,
):
    """
    Fused kernel that combines sigmoid gating computation with recurrent delta rule update.
    """
    if SPLIT_N_HV_GRID:
        i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        # The GPU wrapper asserts NK == 1. Keep N and HV on independent grid
        # axes so large GLM5 decode batches do not exceed CUDA's grid limit.
        i_k = 0
    else:
        i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i_n, i_hv = i_nh // HV, i_nh % HV
    # PDL: overlap this kernel's prologue with the producer (the KDA/GDN
    # conv1d_update). All global loads below happen after the wait, so
    # numerics are unchanged. The immediate trigger releases the LAUNCH of
    # the next PDL kernel so its prologue overlaps this whole body;
    # consumers' own gdc_wait still fences on full completion.
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * stride_q + i_h * K + o_k
    p_k = k + bos * stride_k + i_h * K + o_k
    p_v = v + bos * stride_v + i_hv * V + o_v
    p_b = b + bos * stride_b + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    # Gating computation pointers
    p_A_log = A_log + i_hv
    if IS_KDA:
        p_a = a + bos * stride_a + i_hv * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k
    else:
        p_a = a + bos * stride_a + i_hv
        p_dt_bias = dt_bias + i_hv

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    if IS_VARLEN:
        num_seqs = tl.num_programs(1) if SPLIT_N_HV_GRID else tl.num_programs(2) // HV
        if i_n == num_seqs - 1:
            # Graph padding has no tokens in cu_seqlens, so the recurrent loop
            # never writes its output. Clear the unused tail in the last
            # sequence's programs, without touching real tokens or state slots.
            for pad_token in range(eos, all):
                p_pad = o + ((i_k * all + pad_token) * HV + i_hv) * V + o_v
                tl.store(p_pad, 0.0, mask=mask_v)

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        # Slot stride comes from the caller (h0_source.stride(0)): the state pool
        # may be an envelope-strided view (page-major / unified memory), where the
        # per-slot pitch spans ALL layers' state, not HV*K*V. int64: envelope
        # pitches overflow an int32 index product.
        idx = tl.load(h0_indices + i_n).to(tl.int64)
        if idx >= 0:
            p_h0 = (
                h0_source
                + idx * stride_h0_source
                + i_hv * K * V
                + o_v[None, :] * K
                + o_k[:, None]
            )
            b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    # Preload tree attention data if needed
    if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
        token_indices = tl.arange(0, NP2_T)
        mask_retrieve = token_indices < T
        retrieve_parent_token_base = (
            retrieve_parent_token_ptr
            + (i_n * stride_retrieve_parent_token_seq)
            + token_indices * stride_retrieve_parent_token_token
        )
        parent_idx_tokens = tl.load(
            retrieve_parent_token_base, mask=mask_retrieve, other=0
        )

    # Prepare intermediate state cache index if enabled. int64: the buffer is
    # contiguous but `cache_idx * cache_steps * HV * K * V` can exceed int32 for
    # large slot counts.
    cache_idx = -1
    if CACHE_INTERMEDIATE_STATES or CACHE_U_TUPLES:
        cache_idx = tl.load(intermediate_state_indices + i_n).to(tl.int64)

    step_idx = 0
    for _ in range(0, T):
        # Tree attention: load parent's cached state
        if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
            # step_idx == 0 uses b_h from USE_INITIAL_STATE
            if step_idx != 0 and cache_idx >= 0:
                parent_step_idx = tl.sum(
                    tl.where(token_indices == step_idx, parent_idx_tokens, 0)
                )
                step_offset = parent_step_idx * HV * K * V
                cache_ptr = (
                    intermediate_states_buffer
                    + cache_idx * cache_steps * HV * K * V
                    + step_offset
                    + i_hv * K * V
                    + o_v[None, :] * K
                    + o_k[:, None]
                )
                b_h = tl.load(cache_ptr, mask=mask_h, other=0).to(tl.float32)

        # Load inputs
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        # Compute sigmoid gating
        # Load gating parameters
        b_A_log = tl.load(p_A_log).to(tl.float32)
        if IS_KDA:
            b_a = tl.load(p_a, mask=mask_k, other=0).to(tl.float32)
            b_dt_bias = tl.load(p_dt_bias, mask=mask_k, other=0).to(tl.float32)
        else:
            b_a = tl.load(p_a).to(tl.float32)
            b_dt_bias = tl.load(p_dt_bias).to(tl.float32)

        x = b_a + b_dt_bias
        if USE_LOWER_BOUND:
            # KDA safe gate: lower_bound * sigmoid(exp(A_log) * (a + dt_bias))
            b_g = lower_bound * tl.sigmoid(tl.exp(b_A_log) * x)
        else:
            if MATCH_CUTEDSL_DECODE and IS_KDA:
                # The CuTe decode kernel forms the multiplicative gate directly
                # in base 2. Algebraically this is exp(-A * softplus(x)), but
                # the instruction sequence decides on which side of a BF16
                # state-rounding boundary the result lands.
                b_gate_multiplier = _ex2_approx_ftz_f32(
                    (-_cutedsl_exp(b_A_log))
                    * _lg2_approx_ftz_f32(1.0 + _cutedsl_exp(x))
                )
                b_g = tl.log(b_gate_multiplier)
            else:
                # Compute g = -exp(A_log) * softplus(a + dt_bias)
                beta_x = softplus_beta * x
                # Apply softplus with numerical stability
                softplus_x = tl.where(
                    beta_x <= softplus_threshold,
                    (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
                    x,
                )
                b_g = -tl.exp(b_A_log) * softplus_x

        # Compute beta = sigmoid(b)
        if MATCH_CUTEDSL_DECODE:
            b_beta = b_b
        else:
            b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        # fused ring-write: stash this step's raw inputs + in-kernel gate/beta
        # into the per-slot ring for the commit fold to replay. Must sit here --
        # b_k is still pre-l2norm, b_v still pre-delta, b_g/b_beta are formed,
        # so the fold's replay is bit-identical to the update below. rawk uses
        # the k-head i_h (shared across a GQA group); rawv/g/beta use the v-head
        # i_hv. step_idx < MAX_CACHE_LEN: absorb-inflated rows can exceed the
        # ring; the overflow steps are past the committable prefix, so drop them
        # (writing them would smash the next slot's ring).
        if CACHE_RING:
            if SEPARATE_RING_INDEX:
                ring_slot = tl.load(ring_indices + i_n).to(tl.int64)
            else:
                ring_slot = tl.load(h0_indices + i_n).to(tl.int64)
            if ring_slot >= 0 and step_idx < MAX_CACHE_LEN:
                tl.store(
                    replayssm_rawv
                    + ring_slot * stride_rawv_slot
                    + i_hv * MAX_CACHE_LEN * V
                    + step_idx * V
                    + o_v,
                    b_v.to(replayssm_rawv.dtype.element_ty),
                    mask=mask_v,
                )
                if i_v == 0:
                    tl.store(
                        replayssm_rawk
                        + ring_slot * stride_rawk_slot
                        + i_h * MAX_CACHE_LEN * K
                        + step_idx * K
                        + o_k,
                        b_k.to(replayssm_rawk.dtype.element_ty),
                        mask=mask_k,
                    )
                    # b_g follows IS_KDA: KDA loads a/dt_bias with mask_k, so the
                    # gate is a per-K vector and the ring row is K wide; GDN's is
                    # a scalar per (head, step). The two layouts are not
                    # interchangeable -- storing one into the other's stride is a
                    # shape error, not a slow path -- and memory_pool.py sizes
                    # replayssm_g off the same is_kda test.
                    if IS_KDA:
                        tl.store(
                            replayssm_g
                            + ring_slot * stride_g_slot
                            + i_hv * MAX_CACHE_LEN * K
                            + step_idx * K
                            + o_k,
                            b_g,
                            mask=mask_k,
                        )
                    else:
                        tl.store(
                            replayssm_g
                            + ring_slot * stride_g_slot
                            + i_hv * MAX_CACHE_LEN
                            + step_idx,
                            b_g,
                        )
                    if i_k == 0:
                        tl.store(
                            replayssm_beta
                            + ring_slot * stride_beta_slot
                            + i_hv * MAX_CACHE_LEN
                            + step_idx,
                            b_beta,
                        )

        # Apply L2 normalization if enabled
        if USE_QK_L2NORM_IN_KERNEL:
            if MATCH_CUTEDSL_DECODE:
                q_sum_sq = _cutedsl_qk_sum_squares(b_q, BK)
                k_sum_sq = _cutedsl_qk_sum_squares(b_k, BK)
                q_rsqrt = tl.rsqrt(q_sum_sq + 1e-6)
                k_rsqrt = tl.rsqrt(k_sum_sq + 1e-6)
            else:
                q_sum_sq = tl.sum(b_q * b_q)
                k_sum_sq = tl.sum(b_k * b_k)
                q_rsqrt = 1.0 / tl.sqrt(q_sum_sq + 1e-6)
                k_rsqrt = 1.0 / tl.sqrt(k_sum_sq + 1e-6)
            b_q *= q_rsqrt
            b_k *= k_rsqrt

        b_q = b_q * scale

        # Apply gating to hidden state: h *= exp(g)
        if IS_KDA:
            if MATCH_CUTEDSL_DECODE:
                # The CuTe decode kernel forms the decayed state with packed
                # FMA and a zero addend. Keep that rounding instead of letting
                # the compiler pick a plain multiply.
                b_h = tl.fma(
                    b_h,
                    b_gate_multiplier[:, None],
                    tl.zeros((BK, BV), tl.float32),
                )
            else:
                b_h *= tl.exp(b_g[:, None])
        else:
            b_h *= tl.exp(b_g)

        # Delta rule: v -= sum(h * k, dim=0)
        b_v -= tl.sum(b_h * b_k[:, None], 0)

        # Apply beta gating: v *= beta
        b_v *= b_beta

        # Update hidden state: h += k[:, None] * v[None, :]
        if MATCH_CUTEDSL_DECODE:
            b_h = tl.fma(b_k[:, None], b_v[None, :], b_h)
        elif IS_KDA and (V == 128 and BV == 4):
            # The narrow KDA tile keeps the separate FP32 multiply/add rounding.
            b_h = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                constraints="=f,f,f",
                args=[b_h, b_k[:, None] * b_v[None, :]],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            b_h += b_k[:, None] * b_v[None, :]

        # Compute output: o = sum(h * q, dim=0)
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # Cache intermediate states if enabled
        if CACHE_INTERMEDIATE_STATES:
            if cache_idx >= 0:
                step_offset = step_idx * HV * K * V
                cache_ptr = (
                    intermediate_states_buffer
                    + cache_idx * cache_steps * HV * K * V
                    + step_offset
                    + i_hv * K * V
                    + o_v[None, :] * K
                    + o_k[:, None]
                )
                tl.store(cache_ptr, b_h.to(cache_ptr.dtype.element_ty), mask=mask_h)

        # Lossless-verify tuple cache: store the corrected value u (=b_v here) per
        # position. k (l2-normed) and g are also kept, so any accepted S_p can be
        # replayed post-accept as h = exp(g) * h + k outer u.
        if CACHE_U_TUPLES:
            if cache_idx >= 0:
                u_ptr = (
                    u_states_buffer
                    + cache_idx * cache_steps * HV * V
                    + step_idx * HV * V
                    + i_hv * V
                    + o_v
                )
                tl.store(u_ptr, b_v.to(u_ptr.dtype.element_ty), mask=mask_v)
                # k and g are independent of the V-block, so store them once per
                # (step, v-head) from the i_v==0 program.
                if i_v == 0:
                    k_ptr = (
                        k_states_buffer
                        + cache_idx * cache_steps * HV * K
                        + step_idx * HV * K
                        + i_hv * K
                        + o_k
                    )
                    tl.store(k_ptr, b_k.to(k_ptr.dtype.element_ty), mask=mask_k)
                    g_ptr = (
                        g_states_buffer
                        + cache_idx * cache_steps * HV
                        + step_idx * HV
                        + i_hv
                    )
                    tl.store(g_ptr, b_g.to(g_ptr.dtype.element_ty))
        # A BF16 recurrent-state decode persists its state after every token.
        # Multi-token verification must make that precision boundary visible to
        # the next recurrence step instead of retaining the FP32 accumulator for
        # the whole candidate chain. FP32 state pools must retain the accumulator.
        if ROUND_STATE_TO_BF16:
            b_h = b_h.to(tl.bfloat16).to(tl.float32)

        step_idx += 1

        # Update pointers for next timestep
        p_q += stride_q
        p_k += stride_k
        p_v += stride_v
        p_b += stride_b
        p_o += HV * V
        p_a += stride_a

    # Store final state back to h0_source with bounds checking
    if not DISABLE_STATE_UPDATE:
        if USE_INITIAL_STATE:
            idx = tl.load(h0_indices + i_n).to(tl.int64)
            if idx >= 0:
                p_h0 = (
                    h0_source
                    + idx * stride_h0_source
                    + i_hv * K * V
                    + o_v[None, :] * K
                    + o_k[:, None]
                )
                tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)
