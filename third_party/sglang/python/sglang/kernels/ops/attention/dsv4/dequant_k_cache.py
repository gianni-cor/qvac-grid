# Modified by QVAC Grid. See tools/aot/vendor_sglang.py for the selection rules.
# Generated from SGLang sglang/kernels/ops/attention/dsv4/dequant_k_cache.py by tools/aot/extract_python_kernels.py.
# Kernel definitions are verbatim; values SGLang chooses at import
# time are pinned by kernels/specs/python_kernel_modules.json.

import triton
import triton.language as tl


@triton.jit
def _dequantize_k_cache_paged_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    num_tokens,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    # TOKENS_PER_PROG tokens per program: one [T, NUM_SCALE_TILES, TILE_SIZE]
    # fp8 load, one [T, NUM_SCALE_TILES] scale load, one [T, DIM_ROPE] bf16
    # load. The one-token-per-program shape issued 64-element loads and left
    # the pass at ~12% of HBM peak; the dequant itself is elementwise, so the
    # grid shape does not change any output bit.
    token_ids = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG + tl.arange(
        0, TOKENS_PER_PROG
    ).to(tl.int64)
    tmask = token_ids < num_tokens
    loc = tl.load(page_table_ptr + token_ids, mask=tmask, other=0).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_ids * output_stride_0

    # tl.arange needs a power of two; iterate the 8-padded scale row and mask
    # the pad tile off (NUM_SCALE_TILES == 7).
    tiles = tl.arange(0, PADDED_SCALE_PER_TOKEN)
    inner = tl.arange(0, TILE_SIZE)
    tile_mask = tmask[:, None, None] & (tiles < NUM_SCALE_TILES)[None, :, None]
    fp8_off = (
        token_data_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    fp8_vals = tl.load(buf_fp8_ptr + fp8_off, mask=tile_mask, other=0.0).to(tl.float32)
    scale_u8 = tl.load(
        buf_uint8_ptr + token_scale_base[:, None] + tiles[None, :],
        mask=tmask[:, None],
        other=0,
    ).to(tl.int32)
    scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))
    out_off = (
        out_row_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    tl.store(
        output_ptr + out_off,
        (fp8_vals * scale_pow2[:, :, None]).to(output_ptr.dtype.element_ty),
        mask=tile_mask,
    )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base[:, None] + DIM_NOPE) // 2 + rope_offs[None, :]
    rope_data = tl.load(buf_bf16_ptr + bf16_off, mask=tmask[:, None], other=0.0)
    tl.store(
        output_ptr + out_row_base[:, None] + DIM_NOPE + rope_offs[None, :],
        rope_data,
        mask=tmask[:, None],
    )
