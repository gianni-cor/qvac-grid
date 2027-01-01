"""Render the pinned FlashInfer FA2 and FA3 batch-prefill templates for native dispatch."""
from jinja2 import Environment, StrictUndefined
from native_codegen import write


def render_prefill(source, output, head_dim):
    env = Environment(undefined=StrictUndefined)

    def template(name):
        text = (source / f"batch_prefill_{name}.jinja").read_text()
        # The pinned FA2 planner never selects 32 for this head size, but
        # DISPATCH_CTA_TILE_Q still references it. A static link needs all
        # four instantiations even when a branch is unreachable at runtime.
        return env.from_string(text.replace("[16, 64, 128]", "[16, 32, 64, 128]"))

    # Order is the FlashInfer 0.7.4 FA2 wrapper ABI, including optional scale
    # tensors. Grid's BF16 cache never has quantization scale factors.
    tensors = dict(maybe_custom_mask="uint8_t", maybe_mask_indptr="int32_t",
                   maybe_alibi_slopes="float", maybe_prefix_len_ptr="uint32_t",
                   maybe_token_pos_in_items_ptr="uint16_t", maybe_max_item_len_ptr="uint16_t",
                   maybe_k_cache_sf="uint8_t", maybe_v_cache_sf="uint8_t")
    scalars = dict(logits_soft_cap="double", sm_scale="double", rope_rcp_scale="double",
                   rope_rcp_theta="double", token_pos_in_items_len="int64_t")
    for hopper in (False, True):
        if hopper:
            tensors = dict(maybe_prefix_len_ptr="uint32_t", maybe_token_pos_in_items_ptr="uint16_t",
                           maybe_max_item_len_ptr="uint16_t", maybe_scale_v="float")
            scalars = dict(logits_soft_cap="double", sm_scale="double", scale_v_scalar="double",
                           token_pos_in_items_len="int64_t")
        target = "params.additional_params" if hopper else "params"
        fields = [f"{t}* {k};" for k, t in tensors.items()]
        fields.extend(f"{t} {k};" for k, t in scalars.items())
        args = [f", Optional<ffi::Tensor> {k}" for k in tensors]
        args.extend(f", {t} {k}" for k, t in scalars.items())
        setters = [f"{target}.{k} = {k} ? static_cast<{t}*>({k}->data_ptr()) : nullptr;"
                   for k, t in tensors.items()]
        setters.extend(f"{target}.{k} = {k};" for k in scalars)
        if not hopper:
            setters.append('GRID_CHECK(!maybe_k_cache_sf && !maybe_v_cache_sf);')
        params = dict(dtype_q="nv_bfloat16", dtype_kv="nv_bfloat16", dtype_o="nv_bfloat16",
                      idtype="int32_t", head_dim_qk=head_dim, head_dim_vo=head_dim,
                      pos_encoding_mode="PosEncodingMode::kNone", use_fp16_qk_reduction="false",
                      use_sliding_window="false", use_logits_soft_cap="false", use_token_head_sf="false",
                      require_fp4_kv_cache=False, same_kv_strides_values=["true"],
                      paged_kv_stride_mode="equal", variant_decl="#include <flashinfer/attention/variants.cuh>",
                      variant_name="DefaultAttention<use_custom_mask, false, false, false>",
                      additional_params_decl=" ".join(fields), additional_func_params="".join(args),
                      additional_params_setter=" ".join(setters))
        suffix = "_sm90" if hopper else ""
        if hopper:
            params.update(variant_decl="#include <flashinfer/attention/hopper/variants.cuh>",
                          variant_name="DefaultAttention<false>")
        config = template("sm90_customize_config" if hopper else "customize_config")
        # Give each backend its own parameter types in the static library.
        prefix = ("#define RaggedParams HopperRaggedParams\n#define PagedParams HopperPagedParams\n"
                  if hopper else "")
        write(output / f"batch_prefill{suffix}_config.inc", prefix + config.render(**params))
        for layout in ("paged", "ragged"):
            kernel = template(f"{layout}{suffix}_kernel_inst")
            for index, mask in enumerate(("None", "Causal", "Custom", "MultiItemScoring")):
                write(output / f"batch_prefill_{layout}{suffix}_{index}.cu",
                      kernel.render(mask_mode=f"MaskMode::k{mask}", **params))
