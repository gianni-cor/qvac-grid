# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/kvcache/paged_rows.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def paged_row_offset(loc, page_stride, row_stride, PAGE_SIZE: tl.constexpr):
    """Element offset of token ``loc``'s row; see the module docstring."""
    if PAGE_SIZE == 1:
        return loc * row_stride
    return (loc // PAGE_SIZE) * page_stride + (loc % PAGE_SIZE) * row_stride
