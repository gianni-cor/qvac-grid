# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/embeddings/engram_gather.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _dequant_rows(
    w_base,
    s_base,
    row,
    offs,
    mask,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
):
    # Dequantized fp32 values at columns `offs` of table rows `row`, whose payload
    # and e8m0 scales start at byte addresses `w_base` and `s_base`. MXFP4 rows
    # hold two E2M1 values per byte, the even column in the low nibble.
    if MXFP4:
        byte = tl.load(
            w_base.to(tl.pointer_type(tl.uint8)) + row * (DIM // 2) + offs // 2,
            mask=mask,
            other=0,
        ).to(tl.int32)
        nib = tl.where(offs % 2 == 0, byte & 0xF, byte >> 4)
        # Magnitude code m: 0 -> 0.0, 1 -> 0.5 (fp32 bits 252 << 22), and for
        # m >= 2 the fp32 bits are (m + 252) << 22; every value is exact.
        m = nib & 0x7
        bits = tl.where(m >= 2, (m + 252) << 22, m * (252 << 22))
        # Set the sign bit: before Triton 3.8, -x is 0 - x, which turns -0 into +0.
        vals = (bits | ((nib & 0x8) << 28)).to(tl.float32, bitcast=True)
    else:
        vals = tl.load(
            w_base.to(tl.pointer_type(tl.float8e4nv)) + row * DIM + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    exps = tl.load(
        s_base.to(tl.pointer_type(tl.uint8)) + row * (DIM // BLK) + offs // BLK,
        mask=mask,
        other=0,
    ).to(tl.int32)
    # 2**(e - 127) from the exponent bits: exact, no exp2 rounding or denormal flush.
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, E8M0_ZERO, scale)
    return vals * scale


@triton.jit
def _engram_gather_kernel(
    w_ptr,
    s_ptr,
    ids_ptr,
    dst_ptr,
    out_ptr,
    row_lo,
    row_hi,
    n,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    ROWS: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    HAS_DST: tl.constexpr,
    MXFP4: tl.constexpr,
):
    # ROWS rows per program, so the dependent loads of a row (id, payload,
    # scales) overlap with those of the program's other rows.
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = row < n
    idx = tl.load(ids_ptr + row, mask=valid, other=0).to(tl.int64)
    dst = tl.load(dst_ptr + row, mask=valid, other=0).to(tl.int64) if HAS_DST else row
    # The table holds rows [row_lo, row_hi); an id outside it is not read and
    # comes out as zeros, which is what the sharded all-reduce sums.
    owned = valid & (idx >= row_lo) & (idx < row_hi)
    local = tl.where(owned, idx - row_lo, 0)
    offs = tl.arange(0, DIM)
    vals = _dequant_rows(
        w_ptr.to(tl.int64),
        s_ptr.to(tl.int64),
        local[:, None],
        offs[None, :],
        owned[:, None],
        DIM,
        BLK,
        E8M0_ZERO,
        MXFP4,
    )
    out = tl.where(owned[:, None], vals, 0.0)
    tl.store(
        out_ptr + dst[:, None] * DIM + offs[None, :],
        out.to(tl.bfloat16),
        mask=valid[:, None],
    )


@triton.jit
def _engram_rows_to_token_major_kernel(
    src_ptr,
    dst_ptr,
    n,
    WORLD: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (token, source rank): move that rank's CHUNK values.
    pid = tl.program_id(0).to(tl.int64)
    token, rank = pid // WORLD, pid % WORLD
    src = src_ptr + (rank * n + token) * CHUNK
    dst = dst_ptr + (token * WORLD + rank) * CHUNK
    for start in range(0, CHUNK, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < CHUNK
        tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)
