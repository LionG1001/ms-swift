"""Select the validated MUSA SDPA path for dense causal attention in the benchmark."""

from collections import Counter
from functools import partial
from itertools import accumulate


def causal_sdpa(query, key, value, attention_mask, scale, causal_masks, keep):
    import torch
    from torch.nn.functional import pad, scaled_dot_product_attention

    length, batch, heads, _ = query.shape
    if keep < length:
        query, key, value = query[:keep], key[:keep], value[:keep]
        attention_mask = attention_mask[..., :keep, :keep] if attention_mask is not None else None
    q, k, v = (tensor.permute(1, 2, 0, 3) for tensor in (query, key, value))
    ratio = q.shape[1] // k.shape[1]
    if ratio != 1:
        k, v = (tensor.repeat_interleave(ratio, dim=1) for tensor in (k, v))
    allowed = None
    if attention_mask is not None:
        cache_key = (query.device, keep)
        causal = causal_masks.get(cache_key)
        if causal is None:
            causal = torch.ones((keep, keep), device=query.device, dtype=torch.bool).tril_()
            causal_masks[cache_key] = causal
        allowed = causal & ~attention_mask
    output = scaled_dot_product_attention(
        q, k, v, attn_mask=allowed, is_causal=allowed is None, scale=scale,
    )
    output = output.permute(2, 0, 1, 3).reshape(keep, batch, heads * value.shape[-1])
    if keep < length:
        output = pad(output, (0, 0, 0, 0, 0, length - keep))
    return output.contiguous()


def packed_causal_sdpa(query, key, value, packed, scale):
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    plan = getattr(packed, "qwen36_sdpa_plan", None)
    if plan is None:
        lengths = packed.qwen36_segment_lengths
        if sum(lengths) > query.shape[0] or min(lengths) < 1:
            raise ValueError("Packed causal SDPA received invalid segment lengths.")
        groups = {}
        start = 0
        for length in lengths:
            width = (length + 63) // 64 * 64
            groups.setdefault(width, []).append((start, length))
            start += length
        plan = []
        for width, segments in groups.items():
            starts, sizes = torch.tensor(segments, device=query.device).T
            rows = torch.arange(width, device=query.device).expand(len(segments), -1)
            valid = (rows < sizes[:, None]).flatten().nonzero(as_tuple=True)[0]
            indices = (starts[:, None] + torch.minimum(rows, sizes[:, None] - 1)).flatten()
            plan.append((len(segments), width, indices, valid, indices.index_select(0, valid)))
        packed.qwen36_sdpa_plan = plan
    output = query.new_zeros((query.shape[0], query.shape[1] * value.shape[-1]))
    ratio = query.shape[1] // key.shape[1]
    for batch, width, indices, valid, positions in plan:
        q, k, v = (
            tensor.index_select(0, indices).reshape(batch, width, *tensor.shape[1:]).transpose(1, 2)
            for tensor in (query, key, value)
        )
        k, v = (tensor.repeat_interleave(ratio, dim=1) for tensor in (k, v))
        group = scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        group = group.transpose(1, 2).reshape(-1, output.shape[-1])
        output.index_copy_(0, positions, group.index_select(0, valid))
    return output


def packed_causal_varlen(query, key, value, packed, scale, varlen, *, expand_kv):
    import torch
    from torch.nn.functional import pad

    plan = getattr(packed, "qwen36_varlen_attention_plan", None)
    if plan is None:
        lengths = packed.qwen36_segment_lengths
        ends = tuple(accumulate(lengths, initial=0))
        if not lengths or min(lengths) < 1 or ends[-1] > query.shape[0]:
            raise ValueError("Packed FlashAttention received invalid segment lengths.")
        # Swift's real segment lengths exclude the synthetic padding sequence.
        offsets = torch.tensor(ends, dtype=torch.int32, device=query.device)
        plan = (ends[-1], max(lengths), offsets)
        packed.qwen36_varlen_attention_plan = plan
    valid, max_length, offsets = plan
    q, k, v = (tensor[:valid].contiguous() for tensor in (query, key, value))
    if expand_kv:
        ratio = q.shape[1] // k.shape[1]
        k, v = (tensor.repeat_interleave(ratio, dim=1) for tensor in (k, v))
    output = varlen(
        q, k, v, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
        max_seqlen_q=max_length, max_seqlen_k=max_length,
        softmax_scale=scale, causal=True,
    )
    return pad(output.flatten(1), (0, 0, 0, query.shape[0] - valid)).contiguous()


def enable_musa_sdpa(trainer, *, tilelang=False, grouped_kv=False, attention_prefix=None,
                     packed_backend="sdpa"):
    import torch
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.transformer.enums import AttnMaskType

    varlen = None
    if packed_backend in ("fa2-expanded", "fa2-native"):
        from flash_attn import flash_attn_varlen_func

        varlen = partial(flash_attn_varlen_func, dropout_p=0.0)
    elif packed_backend in ("fa3-expanded", "fa3-native"):
        from flash_attn_3.interface import flash_attn_varlen_func

        varlen = flash_attn_varlen_func
    elif packed_backend != "sdpa":
        raise ValueError(f"Unknown packed attention backend: {packed_backend}.")
    expand_kv = packed_backend.endswith("-expanded")
    packed_counter = "packed_" + packed_backend.replace("-", "_")
    if grouped_kv and not tilelang:
        raise ValueError("Grouped K/V requires the TileLang attention path.")
    if tilelang:
        from torch_kernels.attention import varlen_flash_attention

    counters = Counter()
    causal_masks = {}
    packed_offsets = {}

    def wrap(attention):
        original = attention.forward
        scale = getattr(attention, "softmax_scale", None)

        def forward(query, key, value, attention_mask, attn_mask_type,
                    attention_bias=None, packed_seq_params=None, num_splits=None):
            if (
                attention.training and query.ndim == key.ndim == value.ndim == 3
                and getattr(packed_seq_params, "qwen36_segment_lengths", None) is not None
                and attention_mask is None and attention_bias is None and num_splits is None
                and attn_mask_type in (AttnMaskType.causal, AttnMaskType.padding_causal)
                and query.shape[0] == key.shape[0] == value.shape[0]
                and query.shape[1] % key.shape[1] == 0
            ):
                if varlen is not None:
                    if (
                        query.device.type == "musa" and query.device == key.device == value.device
                        and query.dtype == key.dtype == value.dtype == torch.bfloat16
                        and query.shape[1:] == (16, 256)
                        and key.shape[1:] == value.shape[1:] == (2, 256)
                    ):
                        output = packed_causal_varlen(
                            query, key, value, packed_seq_params, scale, varlen, expand_kv=expand_kv,
                        )
                        counters[packed_counter] += 1
                        return output
                    counters["packed_varlen_fallback"] += 1
                counters["packed_sdpa"] += 1
                return packed_causal_sdpa(query, key, value, packed_seq_params, scale)
            if (
                not attention.training or attn_mask_type != AttnMaskType.causal
                or attention_bias is not None or packed_seq_params is not None or num_splits is not None
                or query.ndim != 4 or query.shape[0] != key.shape[0]
                or query.shape[2] % key.shape[2] != 0
                or (attention_mask is not None and (
                    not isinstance(attention_mask, torch.Tensor) or attention_mask.dtype != torch.bool
                ))
            ):
                counters["fallback"] += 1
                return original(query, key, value, attention_mask, attn_mask_type,
                                attention_bias, packed_seq_params, num_splits)

            if (
                tilelang and attention_mask is None and query.device.type == "musa"
                and query.dtype == key.dtype == value.dtype == torch.bfloat16
                and query.shape == (4096, 4, 16, 256) and key.shape == value.shape == (4096, 4, 2, 256)
                and scale in (None, 256 ** -0.5)
            ):
                offsets = packed_offsets.get(query.device)
                if offsets is None:
                    offsets = torch.arange(0, 4 * 4096 + 1, 4096, dtype=torch.int32, device=query.device)
                    packed_offsets[query.device] = offsets
                q = query.transpose(0, 1).reshape(4 * 4096, 16, 256)
                k, v = (tensor.transpose(0, 1).reshape(4 * 4096, 2, 256) for tensor in (key, value))
                if not grouped_kv:
                    k, v = (tensor.repeat_interleave(8, dim=1) for tensor in (k, v))
                output = varlen_flash_attention(
                    q, k, v, offsets, offsets, 4096, 4096, causal=True, backend="tilelang",
                    block_n=64, bwd_block_m=64, bwd_block_n=32, bwd_threads=256,
                )
                counters["tilelang"] += 1
                if grouped_kv:
                    counters["tilelang_grouped_kv"] += 1
                return output.reshape(4, 4096, 16 * 256).transpose(0, 1).contiguous()

            length, batch = query.shape[:2]
            keep = length
            if (attention_prefix is not None and length in (4096, 16384)
                    and attention_mask is not None
                    and attention_mask.shape == (batch, 1, length, length)
                    and key.shape[:2] == value.shape[:2] == (length, batch)):
                prefix = attention_prefix(attention_mask)
                if prefix is not None and 0 < prefix < length:
                    keep = prefix
                    counters["trimmed_calls"] += 1
                    counters["kernel_query_rows"] += keep * batch
                    counters["available_query_rows"] += length * batch
            counters["sdpa"] += 1
            return causal_sdpa(query, key, value, attention_mask, scale, causal_masks, keep)

        attention.forward = forward

    for model in trainer.unwrapped_models:
        for layer in model.modules():
            if not isinstance(layer, TEDotProductAttention):
                continue
            config = layer.config
            if (
                layer.qkv_format == "sbhd" and config.context_parallel_size == 1
                and config.tensor_model_parallel_size == 1 and config.attention_dropout == 0
                and config.window_size is None and not config.apply_query_key_layer_scaling
                and not config.fp8 and not config.fp4
            ):
                wrap(layer)
                counters["modules"] += 1
    if not counters["modules"]:
        raise ValueError("No compatible dense attention module found.")
    return counters
