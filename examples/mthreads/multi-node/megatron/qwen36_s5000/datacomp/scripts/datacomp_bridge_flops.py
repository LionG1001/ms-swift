"""Qwen3.6-35B-A3B specialization of Megatron Bridge 0.7.1's VLM FLOPs estimate."""

def estimate_model_flops(model, *, padded_tokens, length, patches, patches_squared, merged_tokens, mtp_layers):
    text = model["text_config"]
    vision = model["vision_config"]
    hidden = text["hidden_size"]
    gdn_layers = text["layer_types"].count("linear_attention")
    full_layers = text["layer_types"].count("full_attention")
    if gdn_layers + full_layers != text["num_hidden_layers"] or length not in (4096, 16384):
        raise ValueError("Expected the fixed 4K or 16K unpacked Qwen3.6 decoder layout.")
    if text["layer_types"][-1] == "full_attention":
        full_layers += mtp_layers
    else:
        gdn_layers += mtp_layers
    query = text["num_attention_heads"] * text["head_dim"]
    key_or_value = text["num_key_value_heads"] * text["head_dim"]
    full = 6 * (hidden * (3 * query + 2 * key_or_value) + query * length)
    linear_qk = text["linear_num_key_heads"] * text["linear_key_head_dim"]
    linear_v = text["linear_num_value_heads"] * text["linear_value_head_dim"]
    gdn = 6 * (
        hidden * (2 * linear_qk + 2 * linear_v + 2 * text["linear_num_value_heads"])
        + text["linear_conv_kernel_dim"] * (2 * linear_qk + linear_v)
        + 4 * text["linear_num_value_heads"] * text["linear_value_head_dim"]**2
        + hidden * linear_v
    )
    moe = 18 * hidden * (
        text["num_experts_per_tok"] * text["moe_intermediate_size"]
        + text["shared_expert_intermediate_size"]
    )
    vocabulary = (text["vocab_size"] + 127) // 128 * 128
    logits = 6 * hidden * vocabulary * (1 + mtp_layers)
    mtp = 6 * mtp_layers * (3 * hidden + 2 * hidden**2)
    language = padded_tokens * ((full_layers + gdn_layers) * moe + full_layers * full + gdn_layers * gdn + logits + mtp)

    vision_hidden = vision["hidden_size"]
    vision_mlp = vision["intermediate_size"]
    transformer = vision["depth"] * (
        (8 * vision_hidden**2 + 4 * vision_hidden * vision_mlp) * patches
        + 4 * vision_hidden * patches_squared
    )
    merged_hidden = vision_hidden * vision["spatial_merge_size"]**2
    merger = (1 + len(vision["deepstack_visual_indexes"])) * merged_tokens * (
        2 * merged_hidden**2 + 2 * merged_hidden * vision["out_hidden_size"]
    )
    return language + 3 * (transformer + merger)
