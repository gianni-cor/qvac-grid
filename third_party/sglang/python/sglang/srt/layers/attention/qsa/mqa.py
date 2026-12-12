# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/srt/layers/attention/qsa/mqa.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import tilelang
from tilelang import language as T


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def _tilelang_qsa_mqa_prefill_kernel(
    heads: int,
    head_dim: int,
    block_n: int = 64,
    block_q: int = 32,
    num_stages: int = 3,
    threads: int = 512,
    dtype: str = "bfloat16",
):
    rows = T.dynamic("rows")
    keys = T.dynamic("keys")

    @T.prim_func
    def kernel(
        Q: T.Tensor([rows * heads, head_dim], dtype),  # type: ignore
        K: T.Tensor([keys, head_dim], dtype),  # type: ignore
        Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
        Starts: T.Tensor([rows], T.int32),  # type: ignore
        Ends: T.Tensor([rows], T.int32),  # type: ignore
    ):
        with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
            q_shared = T.alloc_shared([block_q * heads, head_dim], dtype)
            k_shared = T.alloc_shared([block_n, head_dim], dtype)
            scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
            scores_3d = T.reshape(scores, (block_n, block_q, heads))
            reduced = T.alloc_fragment([block_n, block_q], T.float32)
            row_base = bx * block_q
            start_min = T.alloc_var(T.int32)
            end_max = T.alloc_var(T.int32)
            start_min = 2147483647
            end_max = -2147483648
            for qi in T.serial(block_q):
                start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

            T.copy(Q[row_base * heads, 0], q_shared)
            for ni in T.Pipelined(
                T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
            ):
                T.copy(K[start_min + ni * block_n, 0], k_shared)
                T.gemm(
                    k_shared,
                    q_shared,
                    scores,
                    transpose_B=True,
                    clear_accum=True,
                    policy=T.GemmWarpPolicy.FullCol,
                )
                for n, qi, head in T.Parallel(block_n, block_q, heads):
                    scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                for qi, n in T.Parallel(block_q, block_n):
                    Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                        n, qi
                    ]

    return kernel


@tilelang.jit
def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
    rows = T.dynamic("rows")
    keys = T.dynamic("keys")

    @T.prim_func
    def kernel(
        Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
        Starts: T.Tensor([rows], T.int32),  # type: ignore
        Ends: T.Tensor([rows], T.int32),  # type: ignore
    ):
        with T.Kernel(rows, threads=threads) as bx:
            tx = T.thread_binding(0, threads, thread="threadIdx.x")
            for block in T.Pipelined(T.ceildiv(keys, block_k)):
                for item in T.serial(block_k // threads):
                    column = block * block_k + item * threads + tx
                    if column < Starts[bx] or column >= Ends[bx]:
                        Logits[bx, column] = -T.infinity(T.float32)

    return kernel


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
)
def _tilelang_qsa_mqa_decode_kernel(
    heads: int,
    head_dim: int,
    page_size: int = 64,
    ctas_per_row: int = 1,
    min_scored_len: int = 0,
    threads: int = 128,
    dtype: str = "bfloat16",
):
    # The MMA layout needs 64 GEMM rows; a compressed page has full_page // ratio,
    # so pages are packed as sub-pages of one 64-row tile.
    GROUP = 64
    assert GROUP % page_size == 0, page_size
    sub_pages = GROUP // page_size
    batch = T.dynamic("batch")
    pages = T.dynamic("pages")
    max_pages = T.dynamic("max_pages")
    max_model_len = T.dynamic("max_model_len")

    @T.prim_func
    def kernel(
        Q: T.Tensor([batch, 1, heads, head_dim], dtype),  # type: ignore
        KCache: T.Tensor([pages, page_size, 1, head_dim], dtype),  # type: ignore
        PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
        ContextLens: T.Tensor([batch], T.int32),  # type: ignore
        Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
        Scale: T.float32,
    ):
        # A fixed number of CTAs per row strides over that row's groups, so the
        # grid no longer scales with the page-table width (the max context).
        with T.Kernel(batch, ctas_per_row, threads=threads) as (bx, cta):
            q_shared = T.alloc_shared([heads, head_dim], dtype)
            k_shared = T.alloc_shared([GROUP, head_dim], dtype)
            scores = T.alloc_fragment([GROUP, heads], T.float32)
            reduced = T.alloc_fragment([GROUP], T.float32)
            context_len = T.alloc_var(T.int32)
            context_len = ContextLens[bx]
            num_groups = T.ceildiv(context_len, GROUP)

            # Rows at or below min_scored_len select every block, so their
            # scores are never read.
            if context_len > min_scored_len:
                T.copy(Q[bx, 0, :, :], q_shared)
                for step in T.serial(T.ceildiv(num_groups, ctas_per_row)):
                    group = step * ctas_per_row + cta
                    if group < num_groups:
                        # TileLang's pipeliner rejects dynamic loops around smem
                        # copies; unroll the sub-pages at the Python level.
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < context_len:
                                T.copy(
                                    KCache[
                                        PageTable[bx, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[
                                        sp * page_size : (sp + 1) * page_size, :
                                    ],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, head in T.Parallel(GROUP, heads):
                            scores[token, head] = T.max(scores[token, head], 0.0)
                        T.reduce_sum(scores, reduced, dim=1, clear=True)
                        for token in T.Parallel(GROUP):
                            position = group * GROUP + token
                            if position < context_len:
                                Logits[bx, position] = reduced[token] / Scale

    return kernel
