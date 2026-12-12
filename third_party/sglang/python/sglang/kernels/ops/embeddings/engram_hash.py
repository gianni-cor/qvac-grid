# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/embeddings/engram_hash.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _engram_hash_kernel(
    ids_ptr,
    pos_ptr,
    row_ptr,
    starts_ptr,
    slots_ptr,
    hist_ptr,
    token_map_ptr,
    mult_ptr,
    primes_ptr,
    offsets_ptr,
    out_loc_ptr,
    tokens_out_ptr,
    out_ptr,
    num_tokens,
    num_real,
    extend_bs,
    search_steps,
    pad_id,
    image_token_id,
    mm_pad_shift,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    HIST_VIA_SLOTS: tl.constexpr,
    HAS_IMAGE: tl.constexpr,
    COMMIT: tl.constexpr,
    WRITE_TOKENS: tl.constexpr,
    N: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ROWS_FROM_STARTS: tl.constexpr = False,
):
    COLS: tl.constexpr = (N - 1) * H
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < num_tokens
    real = t < num_real
    # Request row r and the token's offset inside its run for this forward.
    if MODE == 0:
        r = t.to(tl.int64)
        off = t * 0
    elif MODE == 1:
        r = (t // BLOCK).to(tl.int64)
        off = t - (t // BLOCK) * BLOCK
    else:
        if ROWS_FROM_STARTS:
            # Upper bound handles adjacent starts from zero-length requests.
            # Resolve rows in registers instead of materializing repeat_interleave.
            # The batch size and step count are runtime values: as constexprs every
            # new batch size would compile and device-load a fresh specialization
            # mid-serving.
            lo = tl.zeros((BLOCK_T,), tl.int32)
            hi = tl.zeros((BLOCK_T,), tl.int32) + extend_bs
            for _ in range(search_steps):
                mid = (lo + hi) // 2
                start = tl.load(
                    starts_ptr + mid, mask=real & (mid < extend_bs), other=0
                )
                right = (mid < extend_bs) & (start <= t)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(right, hi, mid)
            r = tl.maximum(lo - 1, 0).to(tl.int64)
        else:
            r = tl.load(row_ptr + t, mask=real, other=0).to(tl.int64)
        off = t - tl.load(starts_ptr + r, mask=real, other=0).to(tl.int32)
    if HIST_VIA_SLOTS:
        hrow = tl.load(slots_ptr + r, mask=real, other=0).to(tl.int64)
    else:
        hrow = r
    pos = tl.load(pos_ptr + t, mask=tmask, other=0).to(tl.int32)

    t2 = t[:, None]
    s = tl.arange(0, N)[None, :]
    tmask2 = tmask[:, None] & (s >= 0)
    real2 = real[:, None] & (s >= 0)
    off2 = off[:, None]
    # Predecessor at shift s: an earlier token of the same run when s <= off, else
    # history[row, n - 2 - (s - off - 1)]; the history is oldest first.
    from_batch = tl.load(ids_ptr + tl.maximum(t2 - s, 0), mask=tmask2, other=0).to(
        tl.int64
    )
    hcol = tl.minimum(tl.maximum(N - 2 - (s - off2 - 1), 0), N - 2)
    from_hist = tl.load(
        hist_ptr + hrow[:, None] * (N - 1) + hcol, mask=tmask2, other=0
    ).to(tl.int64)
    tok = tl.where(s <= off2, from_batch, from_hist)
    tok = tl.where(real2, tok, 0)
    blk = (pos[:, None] < s) | (real2 == 0)
    if HAS_IMAGE:
        # Scheduler-provided history still carries the multimodal pad ids.
        tok = tl.where(tok >= mm_pad_shift, image_token_id, tok)
        blk = blk | (tok == image_token_id)
    # Once a shift is blocked every older shift is too (cummax along s).
    blocked = tl.cumsum(blk.to(tl.int32), axis=1) > 0
    if WRITE_TOKENS:
        tl.store(tokens_out_ptr + t2 * N + s, tok.to(tl.int32), mask=tmask2)
    if COMMIT:
        # Decode: the token and its n - 2 newest predecessors become the request's
        # history, oldest first. Graph-padded rows (out_cache_loc 0) write nothing.
        live = tl.load(out_loc_ptr + t, mask=real, other=0) != 0
        cmask = real2 & live[:, None] & (s <= N - 2)
        tl.store(
            hist_ptr + hrow[:, None] * (N - 1) + (N - 2 - s),
            tok.to(tl.int32),
            mask=cmask,
        )
    mapped = tl.load(token_map_ptr + tok, mask=tmask2, other=0).to(tl.int64)
    comp = tl.where(blocked, pad_id, mapped)

    h = tl.arange(0, H)[None, :]
    omask = tmask[:, None] & (h >= 0)
    for l in tl.static_range(L):
        mult = tl.load(mult_ptr + l * N + s)
        prod = comp * mult
        for i in tl.static_range(1, N):
            # (i + 1)-gram hash: XOR of the first i + 1 shifts' products.
            rolling = tl.xor_sum(tl.where(s <= i, prod, 0), axis=1)
            primes = tl.load(primes_ptr + l * COLS + (i - 1) * H + h)
            offsets = tl.load(offsets_ptr + l * COLS + (i - 1) * H + h)
            val = rolling[:, None] % primes + offsets
            tl.store(
                out_ptr + t2 * (L * COLS) + l * COLS + (i - 1) * H + h, val, mask=omask
            )


@triton.jit
def _engram_commit_extend_history_kernel(
    history_ptr,
    tokens_ptr,
    slots_ptr,
    starts_ptr,
    lens_ptr,
    out_loc_ptr,
    num_tokens,
    N: tl.constexpr,
    HAS_OUT_LOC: tl.constexpr,
):
    r = tl.program_id(0)
    length = tl.load(lens_ptr + r)
    start = tl.load(starts_ptr + r)
    last = tl.minimum(tl.maximum(start + length - 1, 0), num_tokens - 1)
    live = length > 0
    if HAS_OUT_LOC:
        live = live & (tl.load(out_loc_ptr + last) != 0)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    col = tl.arange(0, N)
    value = tl.load(
        tokens_ptr + last * N + (N - 2 - col),
        mask=live & (col < N - 1),
        other=0,
    )
    tl.store(history_ptr + slot * (N - 1) + col, value, mask=live & (col < N - 1))
