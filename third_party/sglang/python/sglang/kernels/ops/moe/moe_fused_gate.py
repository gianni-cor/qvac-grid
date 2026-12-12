# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/moe/moe_fused_gate.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _router_triton_kernel(
    scores_ptr,  # [M, N] raw logits, fp32/fp16/bf16 (upcast to fp32 on load)
    bias_ptr,  # [N]    fp32/fp16/bf16 (upcast to fp32 on load)
    bias_alt_ptr,
    input_ids_ptr,
    num_token_non_padded_ptr,
    out_weights_ptr,  # [M, K] fp32
    out_indices_ptr,  # [M, K] int32
    out_packed_ptr,  # [M, K] int32 (HAS_PACKED)
    M,
    routed_scaling_factor,
    moe_softcapping,
    N: tl.constexpr,
    K: tl.constexpr,  # total topk (includes fused shared experts)
    K_ROUTED: tl.constexpr,  # K - num_fused_shared_experts
    BLOCK_M: tl.constexpr,  # rows processed per program (row tiling)
    BLOCK_N: tl.constexpr,  # >= N, power of 2
    BLOCK_K: tl.constexpr,  # >= K, power of 2
    N_GROUP: tl.constexpr,  # expert groups (1 = ungrouped)
    TOPK_GROUP: tl.constexpr,  # groups kept per token (grouped routing)
    EXPERTS_PER_GROUP: tl.constexpr,  # N // N_GROUP
    BLOCK_G: tl.constexpr,  # >= N_GROUP, power of 2
    SCORING_FUNC: tl.constexpr,  # 0 = sigmoid, 1 = sqrtsoftplus, 2 = softmax
    SQRTSOFTPLUS_LOG1P: tl.constexpr,  # sqrtsoftplus via log1p (V4.1 numerics)
    HAS_SOFTCAP: tl.constexpr,  # tanh softcapping (softmax only)
    RENORMALIZE: tl.constexpr,
    APPLY_SCALE: tl.constexpr,  # apply_routed_scaling_factor_on_output
    HAS_BIAS: tl.constexpr,
    HAS_TOKEN_BIAS: tl.constexpr,
    BIAS_ALT_TOKEN_ID: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    HAS_PACKED: tl.constexpr,
    RENORMALIZE_EPSILON: tl.constexpr,
    USE_PDL: tl.constexpr,
    stride_bias,
    stride_bias_alt,
    stride_input_ids,
    stride_sm,
    stride_sn,
    stride_wm,
    stride_wk,
    stride_im,
    stride_ik,
    stride_pm,
    stride_pk,
) -> None:
    # Row-tiled: each program handles BLOCK_M rows; all reductions run along the
    # expert (N) axis. Tiling rows keeps CTAs large enough to stay occupancy-bound
    # rather than launch-bound at small N (many tiny 1-warp CTAs otherwise).
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    offs_n = tl.arange(0, BLOCK_N)  # [BLOCK_N]
    mask_m = offs_m < M
    mask_n = offs_n < N

    # PDL may start this grid before prior kernel stores are visible. Bias can
    # be produced by a preceding cast or fill kernel, so wait before loading
    # either bias or scores.
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    # Plain softmax routing has no bias, so keep the zero value in registers
    # rather than materializing and clearing a device tensor per call.
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n * stride_bias, mask=mask_n, other=0.0).to(
            tl.float32
        )
    else:
        bias = tl.zeros([BLOCK_N], dtype=tl.float32)
    if HAS_TOKEN_BIAS:
        bias_alt = tl.load(
            bias_alt_ptr + offs_n * stride_bias_alt, mask=mask_n, other=0.0
        ).to(tl.float32)

    live_m = mask_m
    if HAS_PADDING:
        live_m = live_m & (offs_m < tl.load(num_token_non_padded_ptr))
    row_bias = bias[None, :]
    if HAS_TOKEN_BIAS:
        input_ids = tl.load(
            input_ids_ptr + offs_m * stride_input_ids, mask=live_m, other=0
        )
        row_bias = tl.where(
            (input_ids == BIAS_ALT_TOKEN_ID)[:, None], bias_alt[None, :], row_bias
        )

    row_ptr = scores_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn
    mask2d = live_m[:, None] & mask_n[None, :]
    scores = tl.load(row_ptr, mask=mask2d, other=0.0).to(
        tl.float32
    )  # [BLOCK_M, BLOCK_N]

    if SCORING_FUNC == 0:
        # sigmoid(x) = 1 / (1 + exp(-x)); bias is for ranking only, weight is bias-free.
        activated = tl.sigmoid(scores)
        biased = activated + row_bias
    elif SCORING_FUNC == 1:
        if SQRTSOFTPLUS_LOG1P:
            # log1p preserves small positive scores for negative logits.
            sp = tl.where(scores > 20.0, scores, libdevice.log1p(libdevice.exp(scores)))
            activated = libdevice.sqrt(sp)
        else:
            # Open-coded log1p; reproduces the DeepSeek-V4 sqrtsoftplus numerics.
            z = tl.exp(-tl.abs(scores))
            u = 1.0 + z
            exact = u == 1.0
            log1p_z = tl.where(exact, z, z * tl.log(u) / tl.where(exact, 1.0, u - 1.0))
            sp = tl.maximum(scores, 0.0) + log1p_z
            activated = tl.sqrt(sp)
        biased = activated + row_bias
    else:
        # softmax over the row: weight is the softmax probability (bias kept), with
        # optional tanh softcapping. Ranking by the (softcapped, biased) logit is
        # monotonic with the softmax prob, so the topk loop below ranks on `biased`.
        logit = scores
        if HAS_SOFTCAP:
            # tanh(z) = 2*sigmoid(2z) - 1 (avoids relying on tl.math.tanh availability).
            z = logit / moe_softcapping
            logit = moe_softcapping * (2.0 * tl.sigmoid(2.0 * z) - 1.0)
        biased = logit + row_bias
        biased = tl.where(mask_n[None, :], biased, -float("inf"))
        row_max = tl.max(biased, axis=1)[:, None]  # [BLOCK_M, 1]
        exp_row = tl.where(mask_n[None, :], tl.exp(biased - row_max), 0.0)
        row_sum = tl.sum(exp_row, axis=1)[:, None]  # [BLOCK_M, 1]
        activated = exp_row / row_sum

    biased = tl.where(mask_n[None, :], biased, -float("inf"))  # [BLOCK_M, BLOCK_N]

    if SCORING_FUNC == 1 and SQRTSOFTPLUS_LOG1P:
        # Rank NaNs above finite scores, matching torch.topk.
        biased = tl.where(biased == biased, biased, float("inf"))
    else:
        biased = tl.where(biased == biased, biased, -1e30)

    # Grouped routing (DeepSeek-V3 noaux_tc): per-group score = sum of the top-2
    # biased values; keep TOPK_GROUP groups (lowest group id wins ties); mask the
    # experts of dropped groups to -inf before the top-k below. Weight is still the
    # bias-free `activated`. Constexpr N_GROUP <= 1 skips this entirely (ungrouped).
    if N_GROUP > 1:
        offs_g = tl.arange(0, BLOCK_G)  # [BLOCK_G]
        group_of_n = offs_n // EXPERTS_PER_GROUP  # [BLOCK_N]
        group_score = tl.full([BLOCK_M, BLOCK_G], -float("inf"), dtype=tl.float32)
        for g in tl.static_range(N_GROUP):
            in_g = (group_of_n[None, :] == g) & mask_n[None, :]
            vals = tl.where(in_g, biased, -float("inf"))
            top1 = tl.max(vals, axis=1)[:, None]  # [BLOCK_M, 1]
            # Drop only the first copy of the max: a tied max also counts as top2.
            top1_n = tl.min(tl.where(vals == top1, offs_n[None, :], BLOCK_N), axis=1)
            vals2 = tl.where(offs_n[None, :] == top1_n[:, None], -float("inf"), vals)
            top2 = tl.max(vals2, axis=1)[:, None]  # [BLOCK_M, 1]
            group_score = tl.where(offs_g[None, :] == g, top1 + top2, group_score)

        gcur = group_score
        keep = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for _i in tl.static_range(TOPK_GROUP):
            gmax = tl.max(gcur, axis=1)[:, None]  # [BLOCK_M, 1]
            glane = tl.where(gcur == gmax, offs_g[None, :], N_GROUP + 1)
            win_g = tl.min(glane, axis=1)[:, None]  # [BLOCK_M, 1] lowest-id on ties
            keep = tl.where(group_of_n[None, :] == win_g, 1.0, keep)
            gcur = tl.where(offs_g[None, :] == win_g, -float("inf"), gcur)
        biased = tl.where(keep > 0.0, biased, -float("inf"))

    offs_k = tl.arange(0, BLOCK_K)  # [BLOCK_K]
    mask_k_total = offs_k < K
    mask_k_routed = offs_k < K_ROUTED
    selected_vals = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
    selected_idx = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.int32)

    cur = biased  # [BLOCK_M, BLOCK_N]
    remaining = tl.broadcast_to(mask_n[None, :], (BLOCK_M, BLOCK_N))
    for k in tl.static_range(K_ROUTED):
        max_val = tl.max(cur, axis=1)[:, None]  # [BLOCK_M, 1]
        is_max = remaining & (cur == max_val)
        lane_id = tl.where(is_max, offs_n[None, :], N + 1)  # lowest expert id wins ties
        win_lane = tl.min(lane_id, axis=1)[:, None].to(tl.int32)  # [BLOCK_M, 1]
        win_activated = tl.sum(
            tl.where(offs_n[None, :] == win_lane, activated, 0.0), axis=1
        )[:, None]  # [BLOCK_M, 1]
        slot = offs_k[None, :] == k  # [1, BLOCK_K]
        selected_vals = tl.where(slot, win_activated, selected_vals)
        selected_idx = tl.where(slot, win_lane, selected_idx)
        remaining = remaining & (offs_n[None, :] != win_lane)
        cur = tl.where(remaining, cur, -float("inf"))

    routed_sum = tl.sum(tl.where(mask_k_routed[None, :], selected_vals, 0.0), axis=1)[
        :, None
    ]  # [BLOCK_M, 1]

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if RENORMALIZE:
        if RENORMALIZE_EPSILON > 0.0:
            norm = routed_sum + RENORMALIZE_EPSILON
        else:
            norm = tl.where(routed_sum > 0.0, routed_sum, 1.0)  # [BLOCK_M, 1]
        selected_vals = selected_vals / norm
    if APPLY_SCALE:
        selected_vals = selected_vals * routed_scaling_factor
    if K_ROUTED < K:
        # The shared expert's contribution is independent of routed normalization.
        is_shared = (offs_k[None, :] >= K_ROUTED) & mask_k_total[None, :]
        shared_weight = 1.0 if APPLY_SCALE else 1.0 / routed_scaling_factor
        shared_idx = (N + (offs_k - K_ROUTED)).to(tl.int32)[None, :]
        selected_vals = tl.where(is_shared, shared_weight, selected_vals)
        selected_idx = tl.where(is_shared, shared_idx, selected_idx)
    if HAS_PADDING:
        selected_vals = tl.where(live_m[:, None], selected_vals, 0.0)
        selected_idx = tl.where(live_m[:, None], selected_idx, -1)

    out_w_ptr = (
        out_weights_ptr + offs_m[:, None] * stride_wm + offs_k[None, :] * stride_wk
    )
    out_i_ptr = (
        out_indices_ptr + offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik
    )
    store_mask = mask_m[:, None] & mask_k_total[None, :]
    tl.store(out_w_ptr, selected_vals, mask=store_mask)
    tl.store(out_i_ptr, selected_idx, mask=store_mask)
    if HAS_PACKED:
        # Must stay bitwise identical to fused_pack_topk.
        w_bits = selected_vals.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
        packed = (selected_idx << 16) | (w_bits & 0xFFFF)
        out_p_ptr = (
            out_packed_ptr + offs_m[:, None] * stride_pm + offs_k[None, :] * stride_pk
        )
        tl.store(out_p_ptr, packed, mask=store_mask)
