# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/op.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Generated from SGLang sglang/kernels/ops/attention/fla/op.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


exp = tl.exp  # FLA_USE_FAST_OPS unset


exp2 = tl.math.exp2  # FLA_USE_FAST_OPS unset


log = tl.log  # FLA_USE_FAST_OPS unset


@triton.jit
def safe_exp(x):
    return exp(tl.where(x <= 0, x, float("-inf")))


gather = tl.gather  # is_gather_supported with Triton 3.8
