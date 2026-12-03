"""Reuse verified DeepEP ACE dispatch metadata for matching checkpoint replays."""

import os
from collections import Counter
from contextvars import ContextVar
from functools import wraps
from typing import NamedTuple


class DispatchRecord(NamedTuple):
    received_indices: object
    received_weights: object
    expert_counts: object
    handle: tuple
    input_indices: object
    input_weights: object
    size: int
    received_payload: object


def enable_deepep_ace_replay(trainer):
    import torch
    from megatron.core.tensor_parallel import activation_replay as replay
    from megatron.core.transformer.moe import fused_a2a

    config = trainer.config
    supported_layout = (
        config.expert_model_parallel_size == 4 and config.recompute_method == "block"
    ) or (
        config.expert_model_parallel_size == 8 and config.pipeline_model_parallel_size == 1
        and config.recompute_method == "uniform" and config.recompute_num_layers == 1
    )
    if (
        not supported_layout or config.recompute_granularity != "full"
        or config.moe_token_dispatcher_type != "flex" or config.moe_flex_dispatcher_backend != "deepep"
        or (config.tensor_model_parallel_size, config.expert_tensor_parallel_size,
            config.context_parallel_size) != (1, 1, 1)
        or config.moe_expert_capacity_factor is not None or config.moe_expert_rank_capacity_factor is not None
        or config.moe_router_padding_for_quantization or config.fp8 or config.fp4
        or config.overlap_moe_expert_parallel_comm or config.cuda_graph_impl != "none"
        or (os.environ.get("USE_DEEPEP_ACE"), os.environ.get("DEEPEP_ACE_NUM_BUFFERS")) != ("1", "1")
        or not replay.reuse_enabled(True)
    ):
        raise ValueError("ACE checkpoint replay requires dropless BF16 flex dispatch and a supported full checkpoint layout.")

    original = fused_a2a.FusedDispatch.forward
    counts = Counter()

    diagnostic = os.environ.get("QWEN36_ACE_REPLAY_DIAGNOSTIC") == "1"
    stable_layers_only = os.environ.get("QWEN36_ACE_REPLAY_STABLE_LAYERS") == "1"
    cache_payload = os.environ.get("QWEN36_ACE_REPLAY_PAYLOAD") == "1"
    samples = {}
    inspect_payload = (
        cache_payload and os.environ.get("QWEN36_ACE_PAYLOAD_SAMPLE") == "1"
        and int(os.environ["RANK"]) in (0, 8)
    )
    if inspect_payload:
        import numpy as np
        from probe_bf16_exponent_range import inspect

        def record_sample(label, tensor):
            if label in samples:
                return
            if (
                tensor.ndim != 2 or tensor.dtype != torch.bfloat16
                or not tensor.size(0) or tensor.size(1) % 64
            ):
                raise ValueError("The sampled ACE payload is not a BF16 row matrix.")
            stride = max(1, (tensor.size(0) + 255) // 256)
            sample = tensor.detach()[::stride].cpu().contiguous()
            bits = sample.view(torch.int16).numpy().view(np.uint16)
            samples[label] = {"original_shape": list(tensor.shape), "sample_rows": sample.size(0),
                              **inspect(bits, 64)}
            counts["payload_samples"] = samples

        old_combine = fused_a2a.FusedCombine.forward

        @wraps(old_combine)
        def sample_combine(ctx, x, *args, **kwargs):
            record_sample("combine_input", x)
            return old_combine(ctx, x, *args, **kwargs)

        fused_a2a.FusedCombine.forward = staticmethod(sample_combine)

    current_layer = ContextVar("ace_replay_layer", default=None)
    eligible_layers = None
    if stable_layers_only:
        kept_gdn = [int(layer) for layer in os.environ.get("QWEN36_SAVE_GDN_LAYERS", "").split(",") if layer]
        if config.expert_model_parallel_size != 8 or kept_gdn != [30, 31, 33, 34, 35, 37, 38, 39]:
            raise ValueError("Selective ACE replay requires the verified PP1/EP8 GDN retention recipe.")
        # Every fourth layer is full attention in this 40-layer Qwen model.
        # Other layers qualify only when their GDN forward is retained.
        eligible_layers = set(range(4, 40, 4)).union(kept_gdn)
        counts["eligible_layers"] = len(eligible_layers)
    if cache_payload:
        if diagnostic or stable_layers_only or config.pipeline_model_parallel_size != 1 or config.expert_model_parallel_size != 8:
            raise ValueError("ACE payload replay requires the serial PP1/EP8 configuration.")
        # These layers have global attention instead of the MATE GDN recurrence.
        eligible_layers = set(range(4, 33, 4))
        counts["eligible_layers"] = len(eligible_layers)
    if diagnostic or stable_layers_only or cache_payload:
        from megatron.core.transformer.transformer_block import TransformerBlock

        blocks = [module for model in trainer.unwrapped_models for module in model.modules()
                  if isinstance(module, TransformerBlock)]
        block, = blocks
        if len(block.layers) != 40:
            raise ValueError("The ACE route hooks expect the 40-layer Qwen decoder.")
        for layer in block.layers:
            manager = layer.mlp.token_dispatcher._comm_manager
            manager.dispatch = _track_layer(manager.dispatch, layer.layer_number, current_layer)

    def compare_routes(record, indices, weights):
        layer = current_layer.get()
        if layer is None:
            raise RuntimeError("Missing decoder layer for the ACE replay diagnostic.")
        old_ids = record.input_indices.sort(dim=-1).values
        new_ids = indices.sort(dim=-1).values
        ordered_mismatches = int((record.input_indices != indices).any(-1).sum())
        different_expert = old_ids != new_ids
        changed_sets = int(different_expert.any(-1).sum())
        same_expert = record.input_indices.unsqueeze(-1) == indices.unsqueeze(-2)
        absolute_delta = (record.input_weights.unsqueeze(-1) - weights.unsqueeze(-2)).abs()
        absolute_delta = absolute_delta.masked_fill(~same_expert, 0)
        counters = {
            "compared_rows": indices.shape[0],
            "order_only_rows": ordered_mismatches - changed_sets,
            "changed_expert_set_rows": changed_sets,
            "changed_same_expert_weight_rows": int((absolute_delta > 0).any(-1).any(-1).sum()),
        }
        for field, value in counters.items():
            counts[f"layer_{layer}_{field}"] += value
        key = f"layer_{layer}_max_same_expert_weight_delta"
        counts[key] = max(counts[key], float(absolute_delta.max()))

    def forward(ctx, x, token_indices, token_probs, num_experts, group,
                async_finish=False, allocate_on_comm_stream=False):
        signature = ("qwen36_ace_replay", id(group), x.shape, x.dtype, x.device, token_indices.shape,
                     num_experts, async_finish, allocate_on_comm_stream)
        if replay.current_scope() is None or (eligible_layers is not None and current_layer.get() not in eligible_layers):
            return original(ctx, x, token_indices, token_probs, num_experts, group,
                            async_finish, allocate_on_comm_stream)

        if (
            x.device.type != "musa" or x.dtype != torch.bfloat16 or x.ndim != 2
            or token_indices.dtype != torch.int64 or token_probs.dtype != torch.float32
            or token_indices.shape != token_probs.shape or token_indices.shape[0] != x.shape[0]
            or num_experts != 256 or group.size() != config.expert_model_parallel_size
        ):
            raise ValueError("Unexpected inputs for ACE checkpoint replay.")

        verify = diagnostic or trainer.state.iteration == 0
        if not replay.is_replaying():
            before_indices = token_indices.clone() if verify else None
            before_weights = token_probs.clone() if verify else None
            result = original(ctx, x, token_indices, token_probs, num_experts, group,
                              async_finish, allocate_on_comm_stream)
            recv, indices, weights, expert_counts, handle = result
            if inspect_payload:
                record_sample("dispatch_input", x)
                record_sample("dispatch_received", recv)
            if not fused_a2a._buffer.use_ace or handle is None or len(handle) != 5:
                raise RuntimeError("The actual dispatch did not return an ACE handle.")
            stable_handle = tuple(value.clone() if isinstance(value, torch.Tensor) else value for value in handle)
            # ACE may reuse its own buffer after this call. Retain independent storage.
            payload = recv.detach().clone() if cache_payload else None
            sizes = [indices, weights, expert_counts, *stable_handle, payload]
            if payload is not None:
                counts["recorded_payload_bytes"] += payload.numel() * payload.element_size()
            if verify:
                sizes.extend((token_indices, token_probs))
            size = sum(tensor.numel() * tensor.element_size() for tensor in sizes
                       if isinstance(tensor, torch.Tensor))
            if diagnostic:
                counts["input_indices_mutated_by_dispatch"] += int(not torch.equal(before_indices, token_indices))
                counts["input_weights_mutated_by_dispatch"] += int(not torch.equal(before_weights, token_probs))
            record = DispatchRecord(indices.clone(), weights.clone(), expert_counts.clone(), stable_handle,
                                    before_indices, before_weights, size, payload)
            if not replay.cache_store(signature, record, size):
                raise RuntimeError("The ACE checkpoint metadata exceeded the replay budget.")
            counts["recorded"] += 1
            counts["retained_bytes"] += size
            counts["peak_retained_bytes"] = max(counts["peak_retained_bytes"], counts["retained_bytes"])
            return result

        record = replay.cache_lookup(signature)
        if record is None:
            raise RuntimeError("Missing the ACE metadata for this checkpoint invocation.")
        counts["retained_bytes"] -= record.size
        if diagnostic:
            compare_routes(record, token_indices, token_probs)
            counts["diagnostic_replays"] += 1
            return original(ctx, x, token_indices, token_probs, num_experts, group,
                            async_finish, allocate_on_comm_stream)
        if verify:
            fields = (("input indices", record.input_indices, token_indices),
                      ("input weights", record.input_weights, token_probs))
            for name, before, after in fields:
                if before is None or not torch.equal(before, after):
                    raise RuntimeError(f"ACE checkpoint changed {name} on first-step replay.")
            result = original(ctx, x, token_indices, token_probs, num_experts, group,
                              async_finish, allocate_on_comm_stream)
            for name, before, after in zip(("received indices", "received weights", "expert counts"),
                                           record[:3], result[1:4], strict=True):
                if not torch.equal(before, after):
                    raise RuntimeError(f"ACE checkpoint changed {name} on first-step replay.")
            if record.received_payload is not None:
                if not torch.equal(record.received_payload, result[0]):
                    raise RuntimeError("ACE checkpoint changed received BF16 payload during first-step replay.")
                counts["verified_payload"] += 1
            counts["verified"] += 1
            return result

        recv = record.received_payload
        if recv is None:
            buffer = fused_a2a.get_buffer(group, fused_a2a.get_hidden_bytes(x))
            previous = fused_a2a.EventOverlap(fused_a2a.EventHandle()) if async_finish else None
            recv, _, _, _, _, done = buffer.dispatch(
                x, handle=record.handle, previous_event=previous,
                async_finish=async_finish, allocate_on_comm_stream=allocate_on_comm_stream,
            )
            if async_finish:
                done.current_stream_wait()
        else:
            counts["skipped_payload_dispatch"] += 1
        ctx.group = group
        ctx.handle = record.handle
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        counts["cached_dispatch"] += 1
        return recv, record.received_indices, record.received_weights.detach(), record.expert_counts, record.handle

    fused_a2a.FusedDispatch.forward = staticmethod(forward)
    return counts



def _track_layer(dispatch, layer_number, active_layer):
    @wraps(dispatch)
    def tracked(*args, **kwargs):
        marker = active_layer.set(layer_number)
        try:
            return dispatch(*args, **kwargs)
        finally:
            active_layer.reset(marker)

    return tracked
