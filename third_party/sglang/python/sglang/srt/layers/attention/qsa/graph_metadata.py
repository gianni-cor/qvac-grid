# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/srt/layers/attention/qsa/graph_metadata.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _qsa_graph_layout_kernel(
    # Request-level inputs.
    seq_lens_ptr,  # [bs] base lengths
    req_pool_ptr,  # [bs] request pool slots
    extend_lens_ptr,  # [bs] per-request extend lengths (draft extend)
    # Row layout buffers (graph persistent state).
    row_seq_lens_ptr,
    row_prefix_lens_ptr,
    row_req_pool_ptr,
    bs,
    num_tokens,
    num_padding,
):
    pid = tl.program_id(0)

    real_reqs = bs - num_padding
    if pid == bs:
        # Tail program: dummy rows for the static capacity past the real layout.
        row_start = 0
        for j in range(real_reqs):
            row_start += tl.load(extend_lens_ptr + j)
        for row in range(row_start, num_tokens):
            tl.store(row_seq_lens_ptr + row, 1)
            tl.store(row_prefix_lens_ptr + row, 0)
            # Request slot 0 is never allocated: inert for ring stores and
            # in-bounds for every row read.
            tl.store(row_req_pool_ptr + row, 0)
        return

    eff = 0
    offset = 0
    for j in range(bs):
        e_j = tl.where(j < real_reqs, tl.load(extend_lens_ptr + j), 0)
        offset += tl.where(j < pid, e_j, 0)
        eff = tl.where(j == pid, e_j, eff)
    base = tl.load(seq_lens_ptr + pid).to(tl.int32)
    req = tl.load(req_pool_ptr + pid).to(tl.int64)
    prefix = tl.maximum(base - eff, 0)
    limit = base
    for j in range(eff):
        row = offset + j
        seq_len = tl.minimum(prefix + 1 + j, limit)
        tl.store(row_seq_lens_ptr + row, seq_len)
        tl.store(row_prefix_lens_ptr + row, prefix)
        tl.store(row_req_pool_ptr + row, req.to(tl.int32))


@triton.jit
def _qsa_graph_row_metadata_kernel(
    # Row layout buffers (filled by the layout kernel).
    row_seq_lens_ptr,
    row_req_pool_ptr,
    # Graph output buffers.
    compressed_lens_ptr,
    write_locs_ptr,
    page_table_ptr,
    logical_positions_ptr,
    state_slots_ptr,
    ring_locs_ptr,
    # Pool state.
    req_to_token_ptr,
    req_to_token_row_stride,
    max_pages,
    RATIO: tl.constexpr,
    FULL_PAGE: tl.constexpr,  # full-KV tokens per page
    PAGE_BLOCK: tl.constexpr,
    seq_lens_ptr,
    req_pool_ptr,
    row_prefix_lens_ptr,
    bs,
    num_padding,
    extend_len,
    seq_offset,
    MODE: tl.constexpr,
):
    row = tl.program_id(0)
    if MODE == 0 or MODE == 1:
        req_row = row if MODE == 0 else row // extend_len
        real = req_row < bs - num_padding
        base = tl.load(seq_lens_ptr + req_row, real, other=0).to(tl.int32)
        req = tl.load(req_pool_ptr + req_row, real, other=0).to(tl.int64)
        if MODE == 0:
            seq_len = tl.where(real, base + seq_offset, 1)
            prefix = tl.maximum(seq_len - 1, 0)
        else:
            seq_len = tl.where(real, base + row % extend_len + 1, 1)
            prefix = tl.where(real, base, 0)
        if tl.program_id(1) == 0:
            tl.store(row_seq_lens_ptr + row, seq_len)
            tl.store(row_req_pool_ptr + row, req.to(tl.int32))
            tl.store(row_prefix_lens_ptr + row, prefix)
    else:
        seq_len = tl.load(row_seq_lens_ptr + row).to(tl.int32)
        req = tl.load(row_req_pool_ptr + row).to(tl.int64)
    token_row = req * req_to_token_row_stride
    if tl.program_id(1) == 0:
        current = tl.maximum(seq_len - 1, 0)
        last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)

        compressed = seq_len // RATIO
        tl.store(compressed_lens_ptr + row, compressed)

        # The page-aligned allocator keeps each compression group inside one page,
        # so last_loc // RATIO is the group's compressed slot; slot 0 is the padding slot.
        boundary = (seq_len > 0) & (seq_len % RATIO == 0)
        write_loc = tl.where(boundary, last_loc // RATIO, 0)
        tl.store(write_locs_ptr + row, write_loc)

        tl.store(logical_positions_ptr + row, current)
        tl.store(state_slots_ptr + row, req * RATIO + (current % RATIO).to(tl.int64))
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RATIO + (member % RATIO).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))

    # Page-table entries are the request's FULL-KV page ids, read from the
    # page-aligned req_to_token row; the scoring kernels turn them into
    # compressed slots as page_id * (FULL_PAGE // RATIO) + block_in_page.
    table_row = page_table_ptr + row.to(tl.int64) * max_pages
    offs = tl.arange(0, PAGE_BLOCK)
    row_width_pages = req_to_token_row_stride // FULL_PAGE
    idx = tl.program_id(1) * PAGE_BLOCK + offs
    valid = idx < tl.minimum(max_pages, row_width_pages)
    loc = tl.load(req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0)
    tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)
