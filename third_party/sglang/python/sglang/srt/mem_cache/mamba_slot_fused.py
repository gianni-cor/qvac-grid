# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/srt/mem_cache/mamba_slot_fused.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _fused_slot_clear_kernel(
    ptr_arr,
    feat_arr,
    layer_stride_arr,
    slot_stride_arr,
    index_arr,
    MAX_FEAT_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    iid = tl.program_id(0)
    tid = tl.program_id(1)
    lid = tl.program_id(2)
    base_addr = tl.load(ptr_arr + tid)
    feat = tl.load(feat_arr + tid)
    slot = tl.load(index_arr + iid)
    base = base_addr.to(tl.pointer_type(tl.bfloat16))
    row = (
        base
        + lid * tl.load(layer_stride_arr + tid)
        + slot * tl.load(slot_stride_arr + tid)
    )
    zeros = tl.zeros((BLOCK,), dtype=tl.bfloat16)
    for fb in tl.static_range(MAX_FEAT_BLOCKS):
        cols = fb * BLOCK + tl.arange(0, BLOCK)
        tl.store(row + cols, zeros, mask=cols < feat)


@triton.jit
def _fused_slot_copy_kernel(
    ptr_arr,
    feat_arr,
    layer_stride_arr,
    slot_stride_arr,
    src_arr,
    dst_arr,
    MAX_FEAT_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    iid = tl.program_id(0)
    tid = tl.program_id(1)
    lid = tl.program_id(2)
    base_addr = tl.load(ptr_arr + tid)
    feat = tl.load(feat_arr + tid)
    layer_off = lid * tl.load(layer_stride_arr + tid)
    slot_stride = tl.load(slot_stride_arr + tid)
    base = base_addr.to(tl.pointer_type(tl.bfloat16))
    src_row = base + layer_off + tl.load(src_arr + iid) * slot_stride
    dst_row = base + layer_off + tl.load(dst_arr + iid) * slot_stride
    for fb in tl.static_range(MAX_FEAT_BLOCKS):
        cols = fb * BLOCK + tl.arange(0, BLOCK)
        mask = cols < feat
        tl.store(dst_row + cols, tl.load(src_row + cols, mask=mask), mask=mask)
