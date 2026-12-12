# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
    # Imported here, not at module scope: `current_platform` is a lazy module
    # attribute, so a top-level `from ... import` resolves the platform during
    # this module's import.
# Generated from SGLang sglang/kernels/ops/kvcache/mla_buffer.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl
from sglang.kernels.ops.kvcache.paged_rows import paged_row_offset


@triton.jit
def set_mla_kv_buffer_kernel_norope(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    loc_ptr,
    reserved_skip_index,
    buffer_stride: tl.constexpr,
    nope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 1,
    PAGE_STRIDE: tl.constexpr = 0,
):
    pid_loc = tl.program_id(0)
    pid_blk = tl.program_id(1)

    base = pid_blk * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < nope_dim

    if USE_GDC:
        tl.extra.cuda.gdc_wait()

    loc = tl.load(loc_ptr + pid_loc).to(tl.int64)
    is_valid = loc != reserved_skip_index
    safe_loc = tl.where(is_valid, loc, 0)
    dst_ptr = (
        kv_buffer_ptr
        + paged_row_offset(safe_loc, PAGE_STRIDE, buffer_stride, PAGE_SIZE)
        + offs
    )

    src = tl.load(
        cache_k_nope_ptr + pid_loc * nope_stride + offs,
        mask=mask,
    )
    tl.store(dst_ptr, src, mask=mask & is_valid)

    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()
