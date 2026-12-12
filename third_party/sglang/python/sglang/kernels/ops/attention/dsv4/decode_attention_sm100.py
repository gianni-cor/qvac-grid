# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def inverse_rope_tail(
    out, d, FREQS, pos, freq_stride, HEAD_DIM: tl.constexpr, ROPE_DIM: tl.constexpr
):
    """out (head dims d) with its last ROPE_DIM dims inverse-rotated at position pos. It
    rotates the rounded values, as the model's standalone RoPE kernel reads them."""
    x = out.to(tl.float32)
    is_rope = d >= HEAD_DIM - ROPE_DIM
    freq_index = ((d - (HEAD_DIM - ROPE_DIM)) // 2) * 2
    cos = tl.load(FREQS + pos * freq_stride + freq_index, is_rope, 0)
    sin = tl.load(FREQS + pos * freq_stride + freq_index + 1, is_rope, 0)
    signed = tl.where(d % 2 == 0, -x * sin, x * sin)
    swapped = tl.reshape(tl.flip(tl.reshape(signed, (d.shape[0] // 2, 2)), 1), d.shape)
    rotated = tl.fma(x, cos, swapped)
    return tl.where(is_rope, rotated.to(out.dtype), out)


@triton.jit
def _combine(
    PART,
    MAX,
    SUM,
    SINK,
    OUT,
    FREQS,
    POSITIONS,
    FREQ_STRIDE: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NT: tl.constexpr,
    ST: tl.constexpr,
    H: tl.constexpr,
    BD: tl.constexpr,
):
    b, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t, d = tl.arange(0, ST), tile * BD + tl.arange(0, BD)
    den = tl.load(SUM + (b * NT + t) * H + h, t < NT, 0)
    mx = tl.load(MAX + (b * NT + t) * H + h, t < NT, 0)
    mx = tl.where(den > 0, mx, -float("inf"))
    sink = tl.load(SINK + h)
    m = tl.maximum(tl.max(mx, 0), sink)
    m = tl.where(tl.abs(m) == float("inf"), 0.0, m)
    factor = tl.exp(mx - m)
    denominator = tl.sum(den * factor, 0) + tl.exp(sink - m)
    vals = tl.load(
        PART + ((b * NT + t[:, None]) * H + h) * 512 + d[None, :],
        t[:, None] < NT,
        0,
    )
    out = tl.sum(vals * factor[:, None], 0) / denominator
    out = tl.where((denominator > 0) & (sink != float("inf")), out, 0.0)
    out = out.to(OUT.dtype.element_ty)
    if ROPE_DIM > 0:
        pos = tl.load(POSITIONS + b)
        out = inverse_rope_tail(out, d, FREQS, pos, FREQ_STRIDE, 512, ROPE_DIM)
    tl.store(OUT + (b * H + h) * 512 + d, out)
