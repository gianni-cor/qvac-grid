# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/utils.py
# -*- coding: utf-8 -*-
# Generated from SGLang sglang/kernels/ops/attention/fla/utils.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.




autotune_cache_kwargs = {'cache_results': True}


def check_shared_mem(arch='none', tensor_idx=0):
    return False
