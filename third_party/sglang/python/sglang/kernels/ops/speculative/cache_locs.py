# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/speculative/cache_locs.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["BS"])
def assign_draft_cache_locs_contiguous(
    req_pool_indices,
    req_to_token,
    seq_lens,
    out_cache_loc,
    pool_len: tl.constexpr,
    topk: tl.constexpr,
    speculative_num_steps: tl.constexpr,
    positions=None,
    mrope=None,
    BS=0,
    WRITE_POSITIONS: tl.constexpr = False,
    WRITE_MROPE: tl.constexpr = False,
):
    BLOCK_SIZE: tl.constexpr = 128
    pid = tl.program_id(axis=0)

    copy_len = topk * speculative_num_steps
    out_cache_ptr = out_cache_loc + pid * topk * speculative_num_steps

    # Copy from req_to_token to out_cache_loc
    kv_start = tl.load(seq_lens + pid)
    token_pool = req_to_token + tl.load(req_pool_indices + pid) * pool_len
    num_loop = tl.cdiv(copy_len, BLOCK_SIZE)
    for i in range(num_loop):
        copy_offset = tl.arange(0, BLOCK_SIZE) + i * BLOCK_SIZE
        mask = copy_offset < copy_len
        data = tl.load(token_pool + kv_start + copy_offset, mask=mask)
        tl.store(out_cache_ptr + copy_offset, data, mask=mask)

    if WRITE_POSITIONS:
        topk_offset = tl.arange(0, BLOCK_SIZE)
        tl.store(positions + pid * topk + topk_offset, kv_start, topk_offset < topk)
        if WRITE_MROPE:
            for axis in tl.static_range(3):
                tl.store(
                    mrope + axis * BS * topk + pid * topk + topk_offset,
                    kv_start,
                    topk_offset < topk,
                )


@triton.jit
def _translate_token_ids(ids, v2p, mask, page_size: tl.constexpr):
    """Virtual token ids -> physical ones through the page-level v2p table,
    as `translate_kv_loc` does. A negative id maps to the page-0 sink instead
    of loading before `v2p`."""
    i64 = ids.to(tl.int64)
    vpage = tl.where(i64 < 0, 0, i64 // page_size)
    phys = tl.load(v2p + vpage, mask=mask, other=0)
    return tl.where(i64 < 0, 0, tl.maximum(phys * page_size + i64 % page_size, 0))


@triton.jit
def _load_token_ids(
    row_ptr,
    pos,
    mask,
    v2p,
    page_size: tl.constexpr,
    ENTRY_PAGE_SIZE: tl.constexpr,
    TRANSLATE: tl.constexpr,
):
    """Token ids at positions ``pos`` of one read-source row: the row's own
    entries when token-granular, ``entry * ps + pos % ps`` when page-granular;
    with ``TRANSLATE``, virtual ids mapped through ``v2p`` on the way out."""
    if ENTRY_PAGE_SIZE == 1:
        ids = tl.load(row_ptr + pos, mask=mask)
    else:
        entry = tl.load(row_ptr + pos // ENTRY_PAGE_SIZE, mask=mask, other=0)
        ids = entry.to(tl.int64) * ENTRY_PAGE_SIZE + pos % ENTRY_PAGE_SIZE
    if TRANSLATE:
        ids = _translate_token_ids(ids, v2p, mask, page_size)
    return ids


@triton.jit
def generate_draft_decode_kv_indices(
    req_pool_indices,
    req_to_token,
    paged_kernel_lens,
    kv_indices,
    kv_indptr,
    positions,
    # Runtime, not constexpr: the unified pool's read table is as wide as the
    # iteration's longest row, so a constexpr stride would recompile per width.
    row_stride,
    kv_indices_stride: tl.constexpr,
    kv_indptr_stride: tl.constexpr,
    bs_upper: tl.constexpr,
    iter_upper: tl.constexpr,
    num_tokens_upper: tl.constexpr,
    page_size: tl.constexpr,
    window_size: tl.constexpr = 0,
    sink_size: tl.constexpr = 0,
    NUM_STEPS: tl.constexpr = 0,
    ENTRY_PAGE_SIZE: tl.constexpr = 1,
    # The source's page table (`ReadTable.v2p`), applied with TRANSLATE.
    v2p=None,
    TRANSLATE: tl.constexpr = False,
):
    # window_size > 0 restricts the draft (not the target) to sink_size prefix
    # tokens + the most-recent window_size; window_size == 0 is the identity.
    BLOCK_SIZE: tl.constexpr = 128 if NUM_STEPS == 0 else 512
    pid0 = tl.program_id(axis=0)
    bid = tl.program_id(axis=1)
    topk_id = tl.program_id(axis=2)

    if NUM_STEPS == 0:
        iters = pid0
        num_steps = tl.num_programs(axis=0)
        blk = 0
    else:
        iters = pid0 % NUM_STEPS
        blk = pid0 // NUM_STEPS
        num_steps = NUM_STEPS
        num_blk = tl.num_programs(axis=0) // NUM_STEPS
    num_seqs = tl.num_programs(axis=1)
    topk = tl.num_programs(axis=2)

    kv_indices += kv_indices_stride * iters
    kv_indptr += kv_indptr_stride * iters
    iters += 1

    load_offset = tl.arange(0, bs_upper)
    seq_lens = tl.load(paged_kernel_lens + load_offset, mask=load_offset < bid, other=0)
    seq_len = tl.load(paged_kernel_lens + bid)
    if window_size > 0:
        cap = window_size + sink_size
        seq_lens = tl.minimum(seq_lens, cap)
        seq_len_w = tl.minimum(seq_len, cap)
        s_eff = tl.minimum(sink_size, seq_len)
        recent_start = seq_len - (seq_len_w - s_eff)
    else:
        seq_len_w = seq_len
        s_eff = 0
        recent_start = 0
    cum_seq_len = tl.sum(seq_lens)

    # Update kv_indices
    kv_offset = cum_seq_len * topk + bid * iters * topk + topk_id * (seq_len_w + iters)
    kv_ptr = kv_indices + kv_offset
    token_pool_ptr = req_to_token + tl.load(req_pool_indices + bid) * row_stride

    num_loop = tl.cdiv(seq_len_w, BLOCK_SIZE)
    if NUM_STEPS != 0 and blk >= num_loop and blk > 0:
        return
    if NUM_STEPS == 0:
        copy_offset = tl.arange(0, BLOCK_SIZE)
        for _ in range(num_loop):
            mask = copy_offset < seq_len_w
            src = tl.where(
                copy_offset < s_eff,
                copy_offset,
                recent_start + copy_offset - s_eff,
            )
            data = _load_token_ids(
                token_pool_ptr, src, mask, v2p, page_size, ENTRY_PAGE_SIZE, TRANSLATE
            )
            tl.store(kv_ptr + copy_offset, data, mask=mask)
            copy_offset += BLOCK_SIZE
    else:
        for i in range(blk, num_loop, num_blk):
            copy_offset = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = copy_offset < seq_len_w
            src = tl.where(
                copy_offset < s_eff,
                copy_offset,
                recent_start + copy_offset - s_eff,
            )
            data = _load_token_ids(
                token_pool_ptr, src, mask, v2p, page_size, ENTRY_PAGE_SIZE, TRANSLATE
            )
            tl.store(kv_ptr + copy_offset, data, mask=mask)

    # Extension entries and kv_indptr belong to token block 0 alone; other
    # blocks neither compute nor store them.
    if blk == 0:
        extend_offset = tl.arange(0, iter_upper)
        if page_size == 1 or topk == 1:
            extend_data = _load_token_ids(
                token_pool_ptr,
                seq_len + topk_id * num_steps + tl.arange(0, iter_upper),
                extend_offset < iters,
                v2p,
                page_size,
                ENTRY_PAGE_SIZE,
                TRANSLATE,
            )
        else:
            prefix_len = seq_len
            last_page_len = prefix_len % page_size
            num_new_pages_per_topk = (
                last_page_len + num_steps + page_size - 1
            ) // page_size
            prefix_base = seq_len // page_size * page_size
            start = (
                prefix_base
                + topk_id * num_new_pages_per_topk * page_size
                + last_page_len
            )
            extend_data = _load_token_ids(
                token_pool_ptr,
                start + extend_offset,
                extend_offset < iters,
                v2p,
                page_size,
                ENTRY_PAGE_SIZE,
                TRANSLATE,
            )

        tl.store(
            kv_ptr + seq_len_w + extend_offset,
            extend_data,
            mask=extend_offset < iters,
        )

        # Update kv_indptr
        bs_offset = tl.arange(0, num_tokens_upper)
        zid = bid * topk + topk_id
        if zid == 0:
            zid = num_seqs * topk
        pos_vals = tl.load(positions + bs_offset, mask=bs_offset < zid, other=0)
        if window_size > 0:
            pos_vals = tl.minimum(pos_vals, window_size + sink_size)
        base = tl.sum(pos_vals)
        tl.store(kv_indptr + zid, base + zid * iters)


@triton.jit
def rebuild_compact_draft_req_to_token(
    draft_req_to_token,
    target_req_to_token,
    req_pool_indices,
    suffix_start,
    draft_prefix_lens,
    verify_out_cache_loc,
    verify_loc_stride,
    full_to_swa,
    draft_pool_len: tl.constexpr,
    target_pool_len: tl.constexpr,
    block_size: tl.constexpr,
    HAS_FULL_TO_SWA: tl.constexpr,
):
    """Rebuild one request's draft-local compact req->token row in a single pass.

    Row layout written: [0, prefix_len) = the committed target suffix window
    (target_req_to_token[req, suffix_start : suffix_start + prefix_len]) and
    [prefix_len, prefix_len + block_size) = the verify block slots. Fixed grid,
    per-row data-dependent loop bound; no host reads, so the caller never syncs.
    With HAS_FULL_TO_SWA every id is mapped through ``full_to_swa`` (a draft pool
    indexed by the target's sliding-window ids).
    """
    BLOCK: tl.constexpr = 256
    pid = tl.program_id(axis=0)
    req = tl.load(req_pool_indices + pid).to(tl.int64)
    start = tl.load(suffix_start + pid).to(tl.int64)
    prefix_len = tl.load(draft_prefix_lens + pid).to(tl.int64)
    total = prefix_len + block_size

    src_row = target_req_to_token + req * target_pool_len
    dst_row = draft_req_to_token + req * draft_pool_len
    verify_row = verify_out_cache_loc + pid * verify_loc_stride

    offs = tl.arange(0, BLOCK).to(tl.int64)
    num_loop = tl.cdiv(total, BLOCK)
    for i in range(num_loop):
        col = offs + i * BLOCK
        in_prefix = col < prefix_len
        in_block = (col >= prefix_len) & (col < total)
        src = tl.load(src_row + start + col, mask=in_prefix, other=0)
        blk = tl.load(verify_row + (col - prefix_len), mask=in_block, other=0)
        val = tl.where(in_prefix, src, blk)
        if HAS_FULL_TO_SWA:
            val = tl.load(
                full_to_swa + val.to(tl.int64), mask=in_prefix | in_block, other=0
            )
        tl.store(dst_row + col, val, mask=in_prefix | in_block)


@triton.jit
def assign_extend_cache_locs(
    req_pool_indices,
    req_to_token,
    start_offset,
    end_offset,
    out_cache_loc,
    pool_len: tl.constexpr,
    bs_upper: tl.constexpr,
):
    BLOCK_SIZE: tl.constexpr = 32
    pid = tl.program_id(axis=0)
    kv_start = tl.load(start_offset + pid)
    kv_end = tl.load(end_offset + pid)
    token_pool = req_to_token + tl.load(req_pool_indices + pid) * pool_len

    length_offset = tl.arange(0, bs_upper)
    start = tl.load(start_offset + length_offset, mask=length_offset < pid, other=0)
    end = tl.load(end_offset + length_offset, mask=length_offset < pid, other=0)
    out_offset = tl.sum(end - start, axis=0)

    out_cache_ptr = out_cache_loc + out_offset

    load_offset = tl.arange(0, BLOCK_SIZE) + kv_start
    save_offset = tl.arange(0, BLOCK_SIZE)

    num_loop = tl.cdiv(kv_end - kv_start, BLOCK_SIZE)
    for _ in range(num_loop):
        mask = load_offset < kv_end
        data = tl.load(token_pool + load_offset, mask=mask)
        tl.store(out_cache_ptr + save_offset, data, mask=mask)
        load_offset += BLOCK_SIZE
        save_offset += BLOCK_SIZE
