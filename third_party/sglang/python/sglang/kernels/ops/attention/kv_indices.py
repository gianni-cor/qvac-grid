# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/kv_indices.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def create_flashinfer_kv_indices_triton(
    req_to_token_ptr,  # [max_batch, max_context_len] token table; at
    # ENTRY_PAGE_SIZE > 1 a PAGE-granular table (the unified pool's read table)
    req_pool_indices_ptr,
    page_kernel_lens_ptr,
    kv_indptr,
    kv_start_idx,
    kv_indices_ptr,
    # Runtime, not constexpr: the `RunnerIds`' eager table is allocated at the
    # batch's live width, so a constexpr stride would JIT-specialize per width
    # (a recompile every few decode steps at small page sizes).
    req_to_token_ptr_stride,
    ENTRY_PAGE_SIZE: tl.constexpr = 1,
    TOKEN_BLOCK_PARALLEL: tl.constexpr = False,
    token_mapping=None,
):
    """Gather per-request token ids into a flat CSR kv_indices stream.

    ``ENTRY_PAGE_SIZE == 1`` (default): the source table is token-granular and
    entries are emitted verbatim -- byte-identical to the historical kernel.
    ``ENTRY_PAGE_SIZE == ps``: the source is the `RunnerIds`' PAGE-granular
    read table (entries already physical page ids); token ids are rebuilt
    as ``token = entry * ps + pos % ps``, exact because converting an id keeps
    its offset inside the page.
    ``TOKEN_BLOCK_PARALLEL`` (default False): launched on a 2D grid
    ``(batch, num_blocks)``, the programs of a request stride over its copy
    loop together instead of one program crawling the whole context serially
    (which bottlenecks long-context spec decode, where this kernel runs every
    iteration). With the default, the kernel is the historical
    one-program-per-request loop and 1D launch sites are unaffected.
    ``token_mapping`` remaps gathered token ids in the same pass, preserving -1.
    """
    BLOCK_SIZE: tl.constexpr = 512
    pid = tl.program_id(axis=0)
    if TOKEN_BLOCK_PARALLEL:
        blk = tl.program_id(axis=1)
        num_blk = tl.num_programs(axis=1)
    else:
        blk = 0
        num_blk = 1

    # find the req pool idx, this is for batch to token
    req_pool_index = tl.load(req_pool_indices_ptr + pid).to(tl.int64)
    kv_indices_offset = tl.load(kv_indptr + pid)

    kv_start = 0
    kv_end = 0
    if kv_start_idx:
        kv_start = tl.load(kv_start_idx + pid).to(tl.int32)
        kv_end = kv_start
    kv_end += tl.load(page_kernel_lens_ptr + pid).to(tl.int32)

    num_loop = tl.cdiv(kv_end - kv_start, BLOCK_SIZE)
    if TOKEN_BLOCK_PARALLEL:
        # Blocks with no copy work exit early.
        if blk >= num_loop:
            return
    for i in range(blk, num_loop, num_blk):
        # index into req_to_token_ptr needs to be int64
        offset = tl.arange(0, BLOCK_SIZE).to(tl.int64) + i * BLOCK_SIZE
        mask = offset < kv_end - kv_start
        if ENTRY_PAGE_SIZE == 1:
            data = tl.load(
                req_to_token_ptr
                + req_pool_index * req_to_token_ptr_stride
                + kv_start
                + offset,
                mask=mask,
            )
        else:
            pos = kv_start + offset
            entry = tl.load(
                req_to_token_ptr
                + req_pool_index * req_to_token_ptr_stride
                + pos // ENTRY_PAGE_SIZE,
                mask=mask,
            )
            data = entry.to(tl.int64) * ENTRY_PAGE_SIZE + pos % ENTRY_PAGE_SIZE
        if token_mapping is not None:
            data = tl.load(token_mapping + data, mask=mask & (data >= 0), other=-1)
        tl.store(kv_indices_ptr + kv_indices_offset + offset, data, mask=mask)
