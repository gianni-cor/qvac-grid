# QVAC Grid's CUDA-only sidecar.
from functools import cache
from ._cuda import CudaArch


@cache
def current_arch():
    return CudaArch()
