# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/communication/engram_gather_peer.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl
from sglang.kernels.ops.embeddings.engram_gather import _dequant_rows


@triton.jit
def _engram_gather_peer_kernel(
    ids_ptr,
    ids_stride,
    out_ptr,
    w_bias_ptr,
    s_bias_ptr,
    starts_ptr,
    n_cols,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    ROWS: tl.constexpr,
    LOG2_WORLD: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col_ok = cols < n_cols
    idx = tl.load(ids_ptr + tok * ids_stride + cols, mask=col_ok, other=0).to(tl.int64)
    # Owner = the last shard whose first row is <= idx; starts is padded to a
    # power of two with int64 max, so the search never runs past a real shard.
    owner = tl.zeros([ROWS], dtype=tl.int32)
    for step in tl.static_range(LOG2_WORLD):
        probe = owner + (1 << (LOG2_WORLD - 1 - step))
        start = tl.load(starts_ptr + probe)
        owner = tl.where(start <= idx, probe, owner)
    # Bases are pre-biased by each shard's first row, so a global id indexes them.
    offs = tl.arange(0, DIM)
    mask = col_ok[:, None]
    out = _dequant_rows(
        tl.load(w_bias_ptr + owner)[:, None],
        tl.load(s_bias_ptr + owner)[:, None],
        idx[:, None],
        offs[None, :],
        mask,
        DIM,
        BLK,
        E8M0_ZERO,
        MXFP4,
    )
    # -0 becomes +0, as the zero-fill + sum of the sharded lookup leaves it, so the
    # two lookups agree bit for bit.
    out = tl.where(out == 0.0, 0.0, out)
    dst = out_ptr + (tok * n_cols + cols)[:, None].to(tl.int64) * DIM + offs[None, :]
    tl.store(dst, out.to(tl.bfloat16), mask=mask)
