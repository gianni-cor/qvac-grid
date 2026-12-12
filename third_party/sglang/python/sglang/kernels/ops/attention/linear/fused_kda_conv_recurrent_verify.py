# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/linear/fused_kda_conv_recurrent_verify.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _conv_product(x, weight, ROUND_PRODUCT: tl.constexpr):
    if ROUND_PRODUCT:
        # ROCm's unfused conv uses separately rounded fp32 products. Without
        # this boundary LLVM contracts the fused path into FMAs, which can
        # change the bf16 conv output before the recurrent update.
        return tl.inline_asm_elementwise(
            "v_mul_f32 $0, $1, $2",
            constraints="=v,v,v",
            args=[x.to(tl.float32), weight.to(tl.float32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        return x * weight


@triton.jit
def fused_kda_conv_gating_verify_kernel(
    x,  # [seq_len, dim] packed qkv, pre-conv
    w,  # [dim, W] conv weights
    conv_bias,  # [dim] or dummy
    conv_state,  # [lines, dim, state_len], dim contiguous
    conv_state_indices,  # [B]
    inter_conv_window,  # [lines, steps, dim, W-1] (as strides)
    inter_state_indices,  # [B]
    a,  # [seq_len, HV*K] gate input
    b_gate,  # [seq_len, HV] beta input
    A_log,  # [HV]
    dt_bias,  # [HV*K]
    lower_bound,
    softplus_beta,
    softplus_threshold,
    h0_source,  # [slots, HV, V, K] fp32 ssm states
    h0_indices,  # [B]
    inter_states,  # [lines, cache_steps, HV, V, K] fp32
    o,  # [seq_len, HV, V]
    scale,
    cache_steps,  # allocated step-dim of inter_states
    stride_x_tok,
    stride_w_dim,
    stride_cs_line,
    stride_cs_tok,
    stride_iw_line,
    stride_iw_step,
    stride_iw_dim,
    stride_iw_win,
    stride_a_tok,
    stride_b_tok,
    T: tl.constexpr,
    W: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    SAVE_INTERMEDIATE_WINDOW: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    ROUND_CONV_PRODUCTS: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    # ReplaySSM fused ring-write (spec verify): per-slot rings consumed by the
    # commit-time exact fold (kda_replayssm_spec_decode.py). Off -> dead code.
    replayssm_rawv=None,  # [slots, HV, L, V] activation dtype
    replayssm_rawk=None,  # [slots, H,  L, K] activation dtype
    replayssm_g=None,  # [slots, HV, L, K] fp32
    replayssm_beta=None,  # [slots, HV, L]    fp32
    stride_rawv_slot: tl.constexpr = 0,
    stride_rawk_slot: tl.constexpr = 0,
    stride_g_slot: tl.constexpr = 0,
    stride_beta_slot: tl.constexpr = 0,
    MAX_CACHE_LEN: tl.constexpr = 0,
    CACHE_RING: tl.constexpr = False,
    ring_indices=None,
    SEPARATE_RING_INDEX: tl.constexpr = False,
):
    # PDL: overlap prologue with the tail of the producer qkv-projection GEMM;
    # every global load (conv_state_indices, mixed_qkv, weights) happens after
    # the wait. The immediate trigger releases the LAUNCH of the PDL'd gated
    # norm so its prologue overlaps this kernel's whole (long, latency-bound)
    # body -- consumers' own gdc_wait still fences on full completion. Fired
    # before the padded-slot early return so every CTA triggers explicitly.
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = i_n * T
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # Packed channel offsets inside x / conv_state / weights.
    q_ch = i_h * K + o_k
    k_ch = H * K + i_h * K + o_k
    v_ch = 2 * H * K + i_hv * V + o_v

    # The q/k channels of head i_h are shared by every (v-tile, hv) program
    # mapping to it; exactly one of them owns the state/window writes so the
    # shared channels are written once (values are identical either way).
    is_qk_owner = (i_v == 0) & (i_hv % (HV // H) == 0)

    cs_idx = tl.load(conv_state_indices + i_n).to(tl.int64)
    # Padded rows carry -1 slots; the reference conv kernel early-returns on
    # them (their outputs are never consumed), so skip the whole program.
    if cs_idx < 0:
        return
    cs_base = conv_state + cs_idx * stride_cs_line

    # Conv history (state_len = W-1 columns, oldest -> newest). Matches the
    # reference kernel's col0..col2 preload (KERNEL_WIDTH == 4).
    tl.static_assert(W == 4, "fused KDA verify kernel supports kernel width 4")
    q_c0 = tl.load(cs_base + q_ch + 0 * stride_cs_tok, mask=mask_k, other=0.0)
    q_c1 = tl.load(cs_base + q_ch + 1 * stride_cs_tok, mask=mask_k, other=0.0)
    q_c2 = tl.load(cs_base + q_ch + 2 * stride_cs_tok, mask=mask_k, other=0.0)
    k_c0 = tl.load(cs_base + k_ch + 0 * stride_cs_tok, mask=mask_k, other=0.0)
    k_c1 = tl.load(cs_base + k_ch + 1 * stride_cs_tok, mask=mask_k, other=0.0)
    k_c2 = tl.load(cs_base + k_ch + 2 * stride_cs_tok, mask=mask_k, other=0.0)
    v_c0 = tl.load(cs_base + v_ch + 0 * stride_cs_tok, mask=mask_v, other=0.0)
    v_c1 = tl.load(cs_base + v_ch + 1 * stride_cs_tok, mask=mask_v, other=0.0)
    v_c2 = tl.load(cs_base + v_ch + 2 * stride_cs_tok, mask=mask_v, other=0.0)

    # Conv weights per channel group (column-major over width).
    wq0 = tl.load(w + q_ch * stride_w_dim + 0, mask=mask_k, other=0.0)
    wq1 = tl.load(w + q_ch * stride_w_dim + 1, mask=mask_k, other=0.0)
    wq2 = tl.load(w + q_ch * stride_w_dim + 2, mask=mask_k, other=0.0)
    wq3 = tl.load(w + q_ch * stride_w_dim + 3, mask=mask_k, other=0.0)
    wk0 = tl.load(w + k_ch * stride_w_dim + 0, mask=mask_k, other=0.0)
    wk1 = tl.load(w + k_ch * stride_w_dim + 1, mask=mask_k, other=0.0)
    wk2 = tl.load(w + k_ch * stride_w_dim + 2, mask=mask_k, other=0.0)
    wk3 = tl.load(w + k_ch * stride_w_dim + 3, mask=mask_k, other=0.0)
    wv0 = tl.load(w + v_ch * stride_w_dim + 0, mask=mask_v, other=0.0)
    wv1 = tl.load(w + v_ch * stride_w_dim + 1, mask=mask_v, other=0.0)
    wv2 = tl.load(w + v_ch * stride_w_dim + 2, mask=mask_v, other=0.0)
    wv3 = tl.load(w + v_ch * stride_w_dim + 3, mask=mask_v, other=0.0)

    if HAS_BIAS:
        bias_q = tl.load(conv_bias + q_ch, mask=mask_k, other=0.0).to(tl.float32)
        bias_k = tl.load(conv_bias + k_ch, mask=mask_k, other=0.0).to(tl.float32)
        bias_v = tl.load(conv_bias + v_ch, mask=mask_v, other=0.0).to(tl.float32)

    # Recurrent state tile [BK, BV] over the [V, K]-major state layout.
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    h0_idx = tl.load(h0_indices + i_n)
    if h0_idx >= 0:
        p_h0 = (
            h0_source
            + h0_idx.to(tl.int64) * HV * K * V
            + i_hv * K * V
            + o_v[None, :] * K
            + o_k[:, None]
        )
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    cache_idx = -1
    if CACHE_INTERMEDIATE_STATES:
        cache_idx = tl.load(inter_state_indices + i_n)
    iw_idx = tl.zeros([], dtype=tl.int64)
    if SAVE_INTERMEDIATE_WINDOW:
        iw_idx = tl.load(inter_state_indices + i_n).to(tl.int64)

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv * K + o_k, mask=mask_k, other=0.0).to(tl.float32)

    for t in tl.static_range(T):
        # ---- inline causal conv (reference: bias + c0*w0 + c1*w1 + c2*w2 + x*w3,
        # then silu; accumulation order and dtypes mirror the unfused kernel) ----
        x_q = tl.load(x + (bos + t) * stride_x_tok + q_ch, mask=mask_k, other=0.0)
        x_k = tl.load(x + (bos + t) * stride_x_tok + k_ch, mask=mask_k, other=0.0)
        x_v = tl.load(x + (bos + t) * stride_x_tok + v_ch, mask=mask_v, other=0.0)

        if HAS_BIAS:
            acc_q = bias_q
            acc_k = bias_k
            acc_v = bias_v
        else:
            acc_q = tl.zeros([BK], dtype=tl.float32)
            acc_k = tl.zeros([BK], dtype=tl.float32)
            acc_v = tl.zeros([BV], dtype=tl.float32)
        acc_q += _conv_product(q_c0, wq0, ROUND_CONV_PRODUCTS)
        acc_q += _conv_product(q_c1, wq1, ROUND_CONV_PRODUCTS)
        acc_q += _conv_product(q_c2, wq2, ROUND_CONV_PRODUCTS)
        acc_q += _conv_product(x_q, wq3, ROUND_CONV_PRODUCTS)
        acc_k += _conv_product(k_c0, wk0, ROUND_CONV_PRODUCTS)
        acc_k += _conv_product(k_c1, wk1, ROUND_CONV_PRODUCTS)
        acc_k += _conv_product(k_c2, wk2, ROUND_CONV_PRODUCTS)
        acc_k += _conv_product(x_k, wk3, ROUND_CONV_PRODUCTS)
        acc_v += _conv_product(v_c0, wv0, ROUND_CONV_PRODUCTS)
        acc_v += _conv_product(v_c1, wv1, ROUND_CONV_PRODUCTS)
        acc_v += _conv_product(v_c2, wv2, ROUND_CONV_PRODUCTS)
        acc_v += _conv_product(x_v, wv3, ROUND_CONV_PRODUCTS)

        # Slide the window (reference: col0=col1; col1=col2; col2=x).
        q_c0 = q_c1
        q_c1 = q_c2
        q_c2 = x_q
        k_c0 = k_c1
        k_c1 = k_c2
        k_c2 = x_k
        v_c0 = v_c1
        v_c1 = v_c2
        v_c2 = x_v

        if SAVE_INTERMEDIATE_WINDOW:
            iw_base = inter_conv_window + iw_idx * stride_iw_line + t * stride_iw_step
            if is_qk_owner:
                tl.store(
                    iw_base + q_ch * stride_iw_dim + 0 * stride_iw_win,
                    q_c0,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + q_ch * stride_iw_dim + 1 * stride_iw_win,
                    q_c1,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + q_ch * stride_iw_dim + 2 * stride_iw_win,
                    q_c2,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + k_ch * stride_iw_dim + 0 * stride_iw_win,
                    k_c0,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + k_ch * stride_iw_dim + 1 * stride_iw_win,
                    k_c1,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + k_ch * stride_iw_dim + 2 * stride_iw_win,
                    k_c2,
                    mask=mask_k,
                )
            tl.store(
                iw_base + v_ch * stride_iw_dim + 0 * stride_iw_win, v_c0, mask=mask_v
            )
            tl.store(
                iw_base + v_ch * stride_iw_dim + 1 * stride_iw_win, v_c1, mask=mask_v
            )
            tl.store(
                iw_base + v_ch * stride_iw_dim + 2 * stride_iw_win, v_c2, mask=mask_v
            )

        # SiLU, then round to the activation dtype: the unfused path stores the
        # conv output to a bf16 tensor and reloads it for the recurrence; the
        # explicit round-trip keeps the fused kernel bit-identical.
        acc_q = acc_q / (1 + tl.exp(-acc_q))
        acc_k = acc_k / (1 + tl.exp(-acc_k))
        acc_v = acc_v / (1 + tl.exp(-acc_v))
        b_q = acc_q.to(o.dtype.element_ty).to(tl.float32)
        b_k = acc_k.to(o.dtype.element_ty).to(tl.float32)
        b_v = acc_v.to(o.dtype.element_ty).to(tl.float32)

        # ---- sigmoid-gating delta rule step (mirrors the reference kernel) ----
        b_b = tl.load(b_gate + (bos + t) * stride_b_tok + i_hv).to(tl.float32)
        b_a = tl.load(
            a + (bos + t) * stride_a_tok + i_hv * K + o_k, mask=mask_k, other=0.0
        ).to(tl.float32)

        gx = b_a + b_dt_bias
        if USE_LOWER_BOUND:
            b_g = lower_bound * tl.sigmoid(tl.exp(b_A_log) * gx)
        else:
            beta_x = softplus_beta * gx
            softplus_x = tl.where(
                beta_x <= softplus_threshold,
                (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
                gx,
            )
            b_g = -tl.exp(b_A_log) * softplus_x

        b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        # ReplaySSM ring-write. Must sit here: b_k still pre-l2norm, b_v still
        # pre-delta, b_g/b_beta formed -- so the commit fold's replay is
        # bit-identical to the update below (mirrors the CACHE_RING block in
        # fused_sigmoid_gating_recurrent.py). rawk dedups via is_qk_owner
        # (per k-head); g/beta write once per v-head at i_v == 0. The
        # t < MAX_CACHE_LEN guard drops absorb-overflow steps instead of
        # smashing the next slot's ring.
        if CACHE_RING:
            if SEPARATE_RING_INDEX:
                ring_slot = tl.load(ring_indices + i_n).to(tl.int64)
            else:
                ring_slot = h0_idx.to(tl.int64)
            if ring_slot >= 0 and t < MAX_CACHE_LEN:
                tl.store(
                    replayssm_rawv
                    + ring_slot * stride_rawv_slot
                    + i_hv * MAX_CACHE_LEN * V
                    + t * V
                    + o_v,
                    b_v.to(replayssm_rawv.dtype.element_ty),
                    mask=mask_v,
                )
                if is_qk_owner:
                    tl.store(
                        replayssm_rawk
                        + ring_slot * stride_rawk_slot
                        + i_h * MAX_CACHE_LEN * K
                        + t * K
                        + o_k,
                        b_k.to(replayssm_rawk.dtype.element_ty),
                        mask=mask_k,
                    )
                if i_v == 0:
                    tl.store(
                        replayssm_g
                        + ring_slot * stride_g_slot
                        + i_hv * MAX_CACHE_LEN * K
                        + t * K
                        + o_k,
                        b_g,
                        mask=mask_k,
                    )
                    tl.store(
                        replayssm_beta
                        + ring_slot * stride_beta_slot
                        + i_hv * MAX_CACHE_LEN
                        + t,
                        b_beta,
                    )

        if USE_QK_L2NORM_IN_KERNEL:
            # Reciprocal then multiply, as fused_sigmoid_gating_delta_rule_update does:
            # this kernel must match it bit for bit, and x / y is not x * (1 / y).
            q_rsqrt = 1.0 / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            k_rsqrt = 1.0 / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q *= q_rsqrt
            b_k *= k_rsqrt

        b_q = b_q * scale

        b_h *= tl.exp(b_g[:, None])
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(
            o + ((bos + t) * HV + i_hv) * V + o_v,
            b_o.to(o.dtype.element_ty),
            mask=mask_v,
        )

        if CACHE_INTERMEDIATE_STATES:
            if cache_idx >= 0:
                cache_ptr = (
                    inter_states
                    + cache_idx.to(tl.int64) * cache_steps * HV * K * V
                    + t * HV * K * V
                    + i_hv * K * V
                    + o_v[None, :] * K
                    + o_k[:, None]
                )
                tl.store(cache_ptr, b_h.to(cache_ptr.dtype.element_ty), mask=mask_h)
