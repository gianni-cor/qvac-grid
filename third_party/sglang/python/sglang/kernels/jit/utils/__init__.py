# QVAC Grid FA4 adapter for SGLang's CUDA architecture query.
from sglang.kernels.arch import current_arch


def is_arch_support_pdl():
    return current_arch().supports_pdl
