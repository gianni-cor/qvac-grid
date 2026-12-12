# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/dsv4/candidate_scores.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _candidate_matmul(
    Q,
    K,
    B,
    L,
    S,
    LC,
    N,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    h = tl.arange(0, BH)
    d = tl.arange(0, BD)
    block = tl.load(B + row * BS0 + (n // BLOCK) * BS1, n < N, -1).to(tl.int64)
    pos = block * BLOCK + n % BLOCK
    length = tl.load(L + row)
    valid = (n < N) & (block >= 0) & (pos < length) & (pos < LC)
    q = tl.load(
        Q + row * QS0 + h[:, None] * QS1 + d[None, :] * QS2,
        (h[:, None] < H) & (d[None, :] < D),
        0,
    )
    k = tl.load(
        K + pos[:, None] * KS0 + d[None, :] * KS1, valid[:, None] & (d[None, :] < D), 0
    )
    score = tl.dot(q, tl.trans(k)).to(tl.bfloat16)
    tl.store(
        S + row * H * N + h[:, None] * N + n[None, :],
        score,
        (h[:, None] < H) & (n[None, :] < N),
    )


@triton.jit
def _mask_scores(
    S,
    B,
    L,
    LC,
    N,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    BLOCK: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    block = tl.load(B + row * BS0 + (n // BLOCK) * BS1, n < N, -1).to(tl.int64)
    pos = block * BLOCK + n % BLOCK
    length = tl.load(L + row)
    valid = (block >= 0) & (pos < length) & (pos < LC)
    value = tl.load(S + row * N + n, n < N, 0)
    tl.store(S + row * N + n, tl.where(valid, value, float("-inf")), n < N)
