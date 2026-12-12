# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/srt/layers/logsumexp.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _accumulate_block_lse(x, m_i, l_i):
    """Fold one block of fp32 values into the running (max, sum_exp).

    Per-block max first: a single dominant logit stays exact instead of
    being renormalized against a stale running max. A +/-inf block max
    makes exp(x - m_blk) nan; the true normalized sum_exp there is 1.
    Shared by both kernels so their (max, log_sum) outputs are bitwise
    identical by construction.
    """
    m_blk = tl.max(x)
    l_blk = tl.sum(tl.exp(x - m_blk))
    l_blk = tl.where((m_blk == float("inf")) | (m_blk == float("-inf")), 1.0, l_blk)
    m_i, l_i = _combine_lse(m_i, l_i, m_blk, l_blk)
    return m_i, l_i, m_blk


@triton.jit
def _combine_lse(m_a, l_a, m_b, l_b):
    """Merge two (max, sum_exp) accumulators.

    The tl.where guards keep fully -inf inputs nan-free: exp(-inf - -inf)
    would otherwise poison the sum.
    """
    m_new = tl.maximum(m_a, m_b)
    l_new = l_a * tl.exp(tl.where(m_a == m_new, 0.0, m_a - m_new)) + l_b * tl.exp(
        tl.where(m_b == m_new, 0.0, m_b - m_new)
    )
    return m_new, l_new


@triton.jit
def _row_logsumexp_kernel(
    x_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    row_stride,
    col_stride,
    # int rather than tl.constexpr so triton does not unroll the loop
    num_cols,
    BLOCK_N: tl.constexpr,
):
    # One program per row.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * row_stride

    m_i = float("-inf")
    l_i = 0.0
    for start in range(0, num_cols, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        x = tl.load(
            row_ptr + offs * col_stride, mask=offs < num_cols, other=float("-inf")
        ).to(tl.float32)
        m_i, l_i, _ = _accumulate_block_lse(x, m_i, l_i)

    tl.store(out_max_ptr + row, m_i)
    tl.store(out_log_sum_ptr + row, tl.log(l_i))


@triton.jit
def _fpval_to_key(x):
    """fp32 bits (as uint32) -> unsigned key with float order.

    The standard sign-flip transform, specialized to 32-bit from
    kernels.ops.moe.gate_topk's generic helpers.
    """
    return x ^ tl.where((x & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)


@triton.jit
def _key_to_fpval(x):
    return x ^ tl.where((x & 0x80000000) == 0, 0xFFFFFFFF, 0x80000000)


@triton.jit
def _pack_key(vals, idxs):
    """Pack fp32 value + int32 index into one order-encoding int64 key.

    Key order == candidate order: higher value wins, value ties go to the
    LOWER index. The fp32 bits are mapped through the sign-flip
    transform so unsigned bit order matches float order, then placed above
    the complemented index; all keys land in [0, 2**63), so signed int64
    comparison is the candidate comparison. The 2147483647 (int32 max)
    index sentinel yields the smallest key for a given value, so "empty"
    (-inf, sentinel) candidates lose against everything, including genuine
    -inf lanes.
    """
    sortable = _fpval_to_key(vals.to(tl.uint32, bitcast=True))
    return (sortable.to(tl.int64) << 31) | (2147483647 - idxs).to(tl.int64)


@triton.jit
def _unpack_val(keys):
    sortable = ((keys >> 31) & 0xFFFFFFFF).to(tl.uint32)
    return _key_to_fpval(sortable).to(tl.float32, bitcast=True)


@triton.jit
def _unpack_idx(keys):
    return 2147483647 - (keys & 0x7FFFFFFF).to(tl.int32)


@triton.jit
def _row_logsumexp_topk_kernel(
    x_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    out_top_vals_ptr,
    out_top_idx_ptr,
    row_stride,
    col_stride,
    # int rather than tl.constexpr so triton does not unroll the loop
    num_cols,
    K: tl.constexpr,
    # K rounded up to a power of 2: register tensors need pow2 shapes. The
    # padding slots hold (-inf, sentinel) and lose every comparison.
    K_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per row.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * row_stride

    m_i = float("-inf")
    l_i = 0.0
    slots = tl.arange(0, K_PAD)
    # Running top-K as packed keys, sorted descending. Slots beyond the
    # genuine entries hold the (-inf, sentinel) key, which loses everything.
    run_keys = _pack_key(
        tl.full((K_PAD,), float("-inf"), tl.float32),
        tl.full((K_PAD,), 2147483647, tl.int32),
    )
    kth_key = tl.min(run_keys)

    for start in range(0, num_cols, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        x = tl.load(
            row_ptr + offs * col_stride, mask=offs < num_cols, other=float("-inf")
        ).to(tl.float32)

        m_i, l_i, m_blk = _accumulate_block_lse(x, m_i, l_i)

        # Top-k maintenance. Blocks are visited in ascending column order and
        # the wrapper guarantees the first block holds >= K in-row lanes, so
        # after the first block every running slot carries a genuine index
        # smaller than any later block's. A later block whose max does not
        # strictly beat the running k-th value therefore cannot contribute:
        # on equal values the running entry's lower index wins. The first
        # block must merge unconditionally to displace the sentinel slots.
        # View the block as K_PAD contiguous segments of SEG lanes (a
        # row-major reshape, so no data movement) and surface up to K_PAD
        # candidates per pass: the best available lane of each segment, via
        # minor-axis reductions. Random rows spread their top-K across
        # segments, so a contributing block usually needs one merge pass;
        # the worst case (all K in one segment) needs K.
        SEG: tl.constexpr = BLOCK_N // K_PAD
        x2 = tl.reshape(x, (K_PAD, SEG))
        i2 = start + tl.arange(0, K_PAD)[:, None] * SEG + tl.arange(0, SEG)[None, :]
        avail2 = i2 < num_cols
        go = (start == 0) | (m_blk > _unpack_val(kth_key))
        while go:
            xa2 = tl.where(avail2, x2, float("-inf"))
            cand_vals = tl.max(xa2, axis=1)
            attain = avail2 & (xa2 == cand_vals[:, None])
            cand_idxs = tl.min(tl.where(attain, i2, 2147483647), axis=1)
            # Surfaced lanes are spent either way: winners enter the running
            # top-K and losers lost against a set that only ever improves,
            # so neither can matter again.
            avail2 = avail2 & (i2 != cand_idxs[:, None])

            cand_keys = _pack_key(cand_vals, cand_idxs)
            go = tl.max(cand_keys) > kth_key
            if go:
                # Sorted-sequence merge: max(A, reverse(B)) holds exactly the
                # top-K_PAD of the union (both inputs sorted descending, keys
                # distinct), then re-sort. Compare-exchange networks only; no
                # reductions.
                cand_sorted = tl.sort(cand_keys, descending=True)
                merged = tl.maximum(run_keys, tl.flip(cand_sorted, 0))
                run_keys = tl.sort(merged, descending=True)
                kth_key = tl.max(tl.where(slots == K - 1, run_keys, -1))

    tl.store(out_max_ptr + row, m_i)
    tl.store(out_log_sum_ptr + row, tl.log(l_i))
    out_mask = slots < K
    tl.store(out_top_vals_ptr + row * K + slots, _unpack_val(run_keys), mask=out_mask)
    tl.store(
        out_top_idx_ptr + row * K + slots,
        _unpack_idx(run_keys).to(tl.int64),
        mask=out_mask,
    )
