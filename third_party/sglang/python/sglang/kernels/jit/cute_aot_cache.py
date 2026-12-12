# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
from __future__ import annotations
from typing import Any, Callable, Hashable

CompileKeyType = tuple[Hashable, ...]
CallableFunction = Any


class JITCache:
    """
    In-memory cache for compiled functions.
    """

    def __init__(self):
        self.cache: dict[CompileKeyType, CallableFunction] = {}

    def __setitem__(self, key: CompileKeyType, fn: CallableFunction) -> None:
        self.cache[key] = fn

    def __getitem__(self, key: CompileKeyType) -> CallableFunction:
        return self.cache[key]

    def __contains__(self, key: CompileKeyType) -> bool:
        return key in self.cache

    def clear(self) -> None:
        """
        Clear in-memory cache of compiled functions
        """
        self.cache.clear()


def get_jit_cache(*args, **kwargs):
    return JITCache()
