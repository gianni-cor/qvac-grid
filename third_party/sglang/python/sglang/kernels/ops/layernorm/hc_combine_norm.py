# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/layernorm/hc_combine_norm.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _combine(X, P, h, mask, K: tl.constexpr):
    # All four stream loads go out before the scalar pre loads they are scaled by.
    x0 = tl.load(X + 0 * K + h, mask, 0).to(tl.float32)
    x1 = tl.load(X + 1 * K + h, mask, 0).to(tl.float32)
    x2 = tl.load(X + 2 * K + h, mask, 0).to(tl.float32)
    x3 = tl.load(X + 3 * K + h, mask, 0).to(tl.float32)
    value = tl.full(h.shape, 0, tl.float32)
    value += x0 * tl.load(P + 0).to(tl.float32)
    value += x1 * tl.load(P + 1).to(tl.float32)
    value += x2 * tl.load(P + 2).to(tl.float32)
    value += x3 * tl.load(P + 3).to(tl.float32)
    return value


@triton.jit
def _hc_combine_norm(
    X,
    P,
    W,
    Y,
    SX: tl.constexpr,
    SP: tl.constexpr,
    EPS: tl.constexpr,
    PARTS: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    h = tl.arange(0, 8192)
    mask = (h >= part * (5120 // PARTS)) & (h < (part + 1) * (5120 // PARTS))
    # Issued before the reduction so its latency overlaps the cross-warp sum.
    weight = tl.load(W + h, mask, 0).to(tl.float32)
    value = _combine(X + row * SX, P + row * SP, h, h < 5120, 5120)
    # The unfused combine stores BF16 before RMSNorm reads it.
    value = value.to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(value * value, 0) / 5120 + EPS)
    tl.store(Y + row * 5120 + h, value * inv_rms * weight, mask)


@triton.jit
def _hc_combine_norm_prefill(
    X, P, W, Y, SX: tl.constexpr, SP: tl.constexpr, EPS: tl.constexpr
):
    # Large batches have enough rows to use one CTA per row without repeating
    # the combine and RMS reduction for each output partition.
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 8192)
    value = tl.full((8192,), 0, tl.float32)
    for c in tl.static_range(4):
        pre = tl.load(P + row * SP + c).to(tl.float32)
        x = tl.load(X + row * SX + c * 5120 + h, h < 5120, 0).to(tl.float32)
        value += x * pre
    value = value.to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(value * value, 0) / 5120 + EPS)
    weight = tl.load(W + h, h < 5120, 0).to(tl.float32)
    tl.store(Y + row * 5120 + h, value * inv_rms * weight, h < 5120)
