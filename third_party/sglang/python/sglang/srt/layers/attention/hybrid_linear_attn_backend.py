# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
        # Plan-stream fixup: slot indices / static query_start_loc are
        # draft-independent, but tree verify (topk > 1) copies the
        # draft-produced tree links into the captured buffers on the plan
        # stream, racing the draft — re-copy after the stream join. Eager
        # verify reads the spec_info tensors directly; parent links are
        # derived from these buffers at execution time.
            # Should not happen for the supported config; stay safe and never flush.
# Generated from SGLang sglang/srt/layers/attention/hybrid_linear_attn_backend.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _mul_rn_f32(left, right):
    # Target verify rounds the decay multiply before the rank-1 update because
    # the decayed state is also consumed by the delta reduction. Spell that
    # instruction boundary explicitly so LLVM cannot contract across it.
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [left, right],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fma_rn_f32(left, right, addend):
    # Match ``b_h += b_k * b_v`` in target verify (one RN f32 FMA).
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        [left, right, addend],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _decay_rank1_update(h, e, k, u, USE_PTX: tl.constexpr):
    """h * e (rounded) + k * u (one fma), exactly like target verify's
    ``b_h *= exp(g); ...; b_h += b_k * b_v``."""
    if USE_PTX:
        decayed = _mul_rn_f32(h, e)
        return _fma_rn_f32(k, u, decayed)
    else:
        # The decayed state feeds an fma, not an fadd, so nothing can contract
        # it: it stays a rounded multiply, and tl.fma is a single rounding.
        decayed = h * e
        return tl.fma(k, u, decayed)


@triton.jit
def _recon_kernel(
    ssm_ptr,
    u_ptr,
    k_ptr,
    g_ptr,
    pool_ptr,
    dest_ptr,
    cache_ptr,
    step_ptr,
    V,
    K,
    num_slots,
    num_cache_slots,
    BLOCK: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    NVB: tl.constexpr,
    USE_PTX: tl.constexpr,
    s_l,
    s_slot,
    s_hv,
    s_v,
    s_k,
    cu_l,
    cu_slot,
    cu_t,
    cu_hv,
    cu_v,
    ck_l,
    ck_slot,
    ck_t,
    ck_hv,
    ck_k,
    cg_l,
    cg_slot,
    cg_t,
    cg_hv,
):
    pid_l = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1)
    pid2 = tl.program_id(2)
    hv = pid2 // NVB
    vb = pid2 % NVB
    step = tl.load(step_ptr + pid_r)
    pool = tl.load(pool_ptr + pid_r).to(tl.int64)
    dest = tl.load(dest_ptr + pid_r).to(tl.int64)
    cache = tl.load(cache_ptr + pid_r).to(tl.int64)
    # Same validity rule as the upstream fused_mamba_state_scatter_with_mask:
    # nothing is read or written for a row whose step is negative or whose
    # pool / dest / cache index is out of range (e.g. a -1 pad slot).
    valid = (
        (step >= 0)
        & (pool >= 0)
        & (pool < num_slots)
        & (dest >= 0)
        & (dest < num_slots)
        & (cache >= 0)
        & (cache < num_cache_slots)
    )
    if not valid:
        return
    o_v = vb * BV + tl.arange(0, BV)
    o_k = tl.arange(0, BK)
    mv = o_v < V
    mk = o_k < K
    m = mv[:, None] & mk[None, :]
    hv_v_k = hv * s_hv + o_v[:, None] * s_v + o_k[None, :] * s_k
    s_off = pid_l * s_l + pool * s_slot + hv_v_k
    d_off = pid_l * s_l + dest * s_slot + hv_v_k
    h = tl.load(ssm_ptr + s_off, mask=m, other=0.0).to(tl.float32)
    for t in range(BLOCK):
        active = t <= step
        g = tl.load(g_ptr + pid_l * cg_l + cache * cg_slot + t * cg_t + hv * cg_hv).to(
            tl.float32
        )
        u = tl.load(
            u_ptr + pid_l * cu_l + cache * cu_slot + t * cu_t + hv * cu_hv + o_v * cu_v,
            mask=mv,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + pid_l * ck_l + cache * ck_slot + t * ck_t + hv * ck_hv + o_k * ck_k,
            mask=mk,
            other=0.0,
        ).to(tl.float32)
        # A single algebraic expression contracts a different multiply into
        # FMA on CUDA and creates 1-2 ULP drift. Mirror target verify exactly.
        updated = _decay_rank1_update(h, tl.exp(g), k[None, :], u[:, None], USE_PTX)
        h = tl.where(active, updated, h)
    tl.store(ssm_ptr + d_off, h.to(ssm_ptr.dtype.element_ty), mask=m)
