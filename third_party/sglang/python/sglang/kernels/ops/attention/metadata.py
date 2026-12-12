# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/metadata.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def get_num_kv_splits_triton(
    num_kv_splits_ptr,
    seq_lens_ptr,
    num_seq,
    num_group,
    num_head,
    num_kv_head,
    max_kv_splits,
    device_core_count,
    MAX_NUM_SEQ: tl.constexpr,
    uneven_batch_ptr=None,
):
    # TODO: this method is tunable, we need more online serving data to tune it
    offs_seq = tl.arange(0, MAX_NUM_SEQ)
    mask_seq = offs_seq < num_seq

    seq_lens = tl.load(seq_lens_ptr + offs_seq, mask=mask_seq, other=0)
    max_seq_len = tl.max(seq_lens)
    seq_lens = tl.load(seq_lens_ptr + offs_seq, mask=mask_seq, other=max_seq_len)
    min_seq_len = tl.min(seq_lens)
    if max_seq_len * 8 < min_seq_len * 10:
        min_seq_len = max_seq_len
    if uneven_batch_ptr is not None:
        tl.store(uneven_batch_ptr, (min_seq_len < max_seq_len).to(tl.int32))
    max_kv_splits_1 = tl.minimum(tl.cdiv(max_seq_len, min_seq_len), max_kv_splits)
    kv_chunk_size_1 = tl.cdiv(max_seq_len, max_kv_splits_1)

    # NOTE: this is a hack to let num_kv_split grows up with seqlen gradually
    ext_seq_len = tl.cast(max_seq_len, tl.float32) / 64.0
    ext_device_core_count = tl.cast(
        device_core_count * tl.maximum(tl.log2(ext_seq_len), 1.0), tl.int32
    )
    block_h, num_kv_group = 16, num_head // num_kv_head
    if num_kv_group == 1:
        token_grid = num_seq * num_group * num_head
    else:
        # from triton_ops/decode_attention.py:_decode_grouped_att_m_fwd
        block_h = tl.minimum(block_h, num_kv_group)
        token_grid = num_seq * num_group * tl.cdiv(num_head, block_h)
    max_kv_splits_2 = tl.minimum(
        tl.cdiv(ext_device_core_count, token_grid), max_kv_splits
    )
    kv_chunk_size_2 = tl.cdiv(max_seq_len, max_kv_splits_2)

    num_kv_splits = tl.maximum(
        tl.cdiv(seq_lens, kv_chunk_size_1), tl.cdiv(seq_lens, kv_chunk_size_2)
    )

    offs_token = offs_seq * num_group
    mask_token = offs_token < num_seq * num_group
    for i in range(0, num_group):
        tl.store(num_kv_splits_ptr + i + offs_token, num_kv_splits, mask=mask_token)


@triton.jit
def _resolve_metadata_page_ids(
    token_ids,
    mask,
    PAGE_SIZE: tl.constexpr,
    page_mapping,
    page_mapping_stride,
    token_mapping=None,
    token_mapping_stride=0,
):
    # Static SWA maps token slots; unified pools map pages. Callers supply
    # the appropriate mapping, and absent mappings compile to an identity.
    if token_mapping is not None:
        token_ids = tl.load(
            token_mapping + token_ids * token_mapping_stride, mask=mask, other=0
        )
    page_ids = token_ids // PAGE_SIZE
    if page_mapping is not None:
        page_ids = tl.maximum(
            tl.load(
                page_mapping + tl.maximum(page_ids, 0) * page_mapping_stride,
                mask=mask,
                other=0,
            ),
            0,
        )
    return page_ids


@triton.jit
def _fused_decode_metadata_kernel(
    seq_lens,
    seq_lens_stride_0,
    req_to_token,
    req_to_token_stride_0,
    req_to_token_stride_1,
    req_pool_indices,
    req_pool_indices_stride_0,
    cache_seqlens_int32,
    cache_seqlens_int32_stride_0,
    cu_seqlens_k,
    cu_seqlens_k_stride_0,
    page_table,
    page_table_stride_0,
    page_table_stride_1,
    swa_page_table,
    swa_page_table_stride_0,
    swa_page_table_stride_1,
    full_to_swa_index_mapping,
    full_to_swa_mapping_stride_0,
    full_v2p,
    full_v2p_stride_0,
    swa_v2p,
    swa_v2p_stride_0,
    B,
    max_seq_pages,
    PAGE_SIZE: tl.constexpr,
    SEQ_LEN_DELTA: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    SKIP_PAGE_TABLE: tl.constexpr,
    ZERO_TAIL: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    # One block computes the sequence lengths and prefix sum.
    if pid_b == 0 and pid_c == 0:
        acc = 0
        for idx in range(B):
            seq = tl.load(seq_lens + idx * seq_lens_stride_0)
            val = (seq + SEQ_LEN_DELTA).to(tl.int32)
            tl.store(cache_seqlens_int32 + idx * cache_seqlens_int32_stride_0, val)
            tl.store(cu_seqlens_k + idx * cu_seqlens_k_stride_0, acc)
            acc += val
        tl.store(cu_seqlens_k + B * cu_seqlens_k_stride_0, acc)

    if SKIP_PAGE_TABLE:
        return
    if max_seq_pages == 0:
        return

    seq_len = tl.load(seq_lens + pid_b * seq_lens_stride_0).to(tl.int32)
    num_live_pages = tl.minimum(
        tl.cdiv(seq_len + SEQ_LEN_DELTA, PAGE_SIZE), max_seq_pages
    )
    col_start = pid_c * BLOCK_COLS
    if not ZERO_TAIL and col_start >= num_live_pages:
        return

    row_idx = tl.load(req_pool_indices + pid_b * req_pool_indices_stride_0)
    cols = col_start + tl.arange(0, BLOCK_COLS)
    live_mask = cols < num_live_pages
    token_ids = tl.load(
        req_to_token
        + row_idx * req_to_token_stride_0
        + cols * PAGE_SIZE * req_to_token_stride_1,
        mask=live_mask,
        other=0,
        cache_modifier=".cg",
    )
    store_mask = cols < max_seq_pages if ZERO_TAIL else live_mask
    full_pages = _resolve_metadata_page_ids(
        token_ids, live_mask, PAGE_SIZE, full_v2p, full_v2p_stride_0
    )
    tl.store(
        page_table + pid_b * page_table_stride_0 + cols * page_table_stride_1,
        full_pages,
        mask=store_mask,
        cache_modifier=".cg",
    )
    if swa_page_table is not None:
        swa_pages = _resolve_metadata_page_ids(
            token_ids,
            live_mask,
            PAGE_SIZE,
            swa_v2p,
            swa_v2p_stride_0,
            full_to_swa_index_mapping,
            full_to_swa_mapping_stride_0,
        )
        tl.store(
            swa_page_table
            + pid_b * swa_page_table_stride_0
            + cols * swa_page_table_stride_1,
            swa_pages,
            mask=store_mask,
            cache_modifier=".cg",
        )
