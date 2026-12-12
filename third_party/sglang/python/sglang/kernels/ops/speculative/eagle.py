# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/speculative/eagle.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["BS", "PREDICT_SIZE"])
def _verify_commit_outputs_kernel(
    predict,
    accept_index,
    accept_lens,
    seq_lens,
    new_seq_lens,
    bonus,
    BS,
    PREDICT_SIZE,
    PREDICT_STRIDE: tl.constexpr,
    INDEX_STRIDE_0: tl.constexpr,
    INDEX_STRIDE_1: tl.constexpr,
    ACCEPT_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    last_steps,
    track_steps,
    correct,
    select,
    ids,
    DRAFT_WIDTH: tl.constexpr,
    TRACK_INTERVAL: tl.constexpr,
):
    row = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    valid = row < BS
    accepted = tl.load(accept_lens + row * ACCEPT_STRIDE, valid, other=1).to(tl.int64)
    length = tl.load(seq_lens + row * SEQ_STRIDE, valid, other=0).to(tl.int64)
    idx = tl.load(
        accept_index + row * INDEX_STRIDE_0 + (accepted - 1) * INDEX_STRIDE_1,
        valid,
        other=0,
    ).to(tl.int64)
    if DRAFT_WIDTH > 0:
        tl.store(last_steps + row, idx - row * DRAFT_WIDTH, valid)
        tl.store(correct + row, accepted - 1, valid)
        tl.store(select + row, row * DRAFT_WIDTH + accepted - 1, valid)
        output_token = tl.load(
            predict + row * PREDICT_STRIDE, row < PREDICT_SIZE, other=0
        )
        tl.store(ids + row, output_token.to(tl.int64), row < PREDICT_SIZE)
        if TRACK_INTERVAL > 0:
            post_length = length + accepted
            crossing = length // TRACK_INTERVAL != post_length // TRACK_INTERVAL
            tracking_position = tl.maximum(
                post_length // TRACK_INTERVAL * TRACK_INTERVAL - length - 1, 0
            )
            track = (
                tl.load(
                    accept_index
                    + row * INDEX_STRIDE_0
                    + tracking_position * INDEX_STRIDE_1,
                    valid & crossing,
                    other=0,
                ).to(tl.int64)
                - row * DRAFT_WIDTH
            )
            tl.store(track_steps + row, tl.where(crossing, track, -1), valid)
    idx = tl.where(idx < 0, idx + PREDICT_SIZE, idx)
    token = tl.load(predict + idx * PREDICT_STRIDE, valid, other=0)
    tl.store(new_seq_lens + row, length + accepted, valid)
    tl.store(bonus + row, token.to(bonus.dtype.element_ty), valid)


@triton.jit(do_not_specialize=["BS"])
def _prepare_draft_extend_lengths_kernel(
    seq_lens,
    prefix_lens,
    extend_lens,
    post_lens,
    BS,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    FRONT: tl.constexpr,
    BLOCK: tl.constexpr,
    positions=None,
    start_locs=None,
    mrope=None,
    MAKE_POSITIONS: tl.constexpr = False,
    MAKE_MROPE: tl.constexpr = False,
):
    row = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    base = tl.load(seq_lens + row * STRIDE, row < BS, other=0).to(tl.int64)
    tl.store(prefix_lens + row, tl.maximum(base - FRONT, 0), row < BS)
    tl.store(extend_lens + row, WIDTH + FRONT, row < BS)
    tl.store(post_lens + row, base + WIDTH, row < BS)
    if MAKE_POSITIONS:
        tl.static_assert(FRONT == 0)
        tl.store(start_locs + row, row * WIDTH, row < BS)
        req = row // WIDTH
        token_base = tl.load(seq_lens + req * STRIDE, row < BS * WIDTH, other=0).to(
            tl.int64
        )
        prefix = tl.maximum(token_base - FRONT, 0).to(tl.int32)
        position = prefix + (row % WIDTH).to(tl.int32)
        tl.store(positions + row, position.to(tl.int64), row < BS * WIDTH)
        if MAKE_MROPE:
            for axis in tl.static_range(3):
                tl.store(
                    mrope + axis * BS * WIDTH + row,
                    position.to(tl.int64),
                    row < BS * WIDTH,
                )
