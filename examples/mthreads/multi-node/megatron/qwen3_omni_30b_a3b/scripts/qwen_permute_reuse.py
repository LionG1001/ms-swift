"""Reuse the AllGather dispatcher's permutation for activations and routing weights."""

import os
import torch


def local_expert_columns(dispatcher, values):
    logical_ids = getattr(dispatcher, '_qwen_logical_experts', None)
    if logical_ids is None:
        indices = dispatcher.local_expert_indices
        return values[:, indices[0]:indices[-1] + 1].contiguous()
    index = dispatcher._qwen_logical_expert_index
    if index is None or index.device != values.device:
        index = torch.tensor(logical_ids, dtype=torch.long, device=values.device)
        dispatcher._qwen_logical_expert_index = index
    return values.index_select(1, index)


def dispatch_with_probs(dispatcher, hidden_states, probs, permute, use_fused, split_cache=None):
    dispatcher.hidden_shape_before_permute = hidden_states.shape
    packet = getattr(dispatcher, '_qwen_local_packet', None)
    if packet is not None:
        dispatcher._qwen_local_packet = None
        dispatcher.local_map, counts, copied = packet
        copied.synchronize()
        local_probs = probs
    else:
        dispatcher.local_map = local_expert_columns(dispatcher, dispatcher.routing_map)
        local_probs = local_expert_columns(dispatcher, probs)
        counts = dispatcher.local_map.sum(dim=0).cpu()
    traffic = getattr(dispatcher, '_qwen_traffic', None)
    if traffic is not None:
        for i, value in enumerate(counts.tolist()):
            traffic[i] += value
    count = counts.sum().item()
    dispatcher.s5000_fused_mapping = use_fused and count > 0
    # Keep logical counts available for traffic accounting until the peer layout is selected.
    reverse = getattr(dispatcher, '_qwen_physical', False)
    if reverse:
        if not getattr(dispatcher, '_qwen_published', False):
            raise RuntimeError('Physical expert order requires a valid peer dispatch on every microbatch')
        counts = counts.flip([0])
        slots = getattr(dispatcher, '_qwen_slots', None)
        if slots is not None:
            counts = counts.index_select(0, slots.cpu)
            slots.calls += 1
    if getattr(dispatcher, '_qwen_published', False):
        from qwen_ep_fanout import FromPeers

        dispatcher._qwen_published = False
        dispatcher.hidden_shape_before_permute = torch.Size((dispatcher.local_map.shape[0], hidden_states.shape[1]))
        hidden, local_probs, index, mapping = FromPeers.apply(
            hidden_states, dispatcher.local_map, local_probs, count,
            (dispatcher._qwen_fanout, reverse, getattr(dispatcher, '_qwen_route_state', None)))
        dispatcher._qwen_fanout_index = index
    elif (dispatcher.s5000_fused_mapping and getattr(dispatcher, '_qwen_compact_permutation', False)
          and dispatcher.local_map.shape[1] == 32 and dispatcher.local_map.dtype == torch.bool
          and dispatcher.local_map.is_contiguous() and local_probs.is_contiguous()
          and local_probs.dtype == torch.bfloat16 and hidden_states.shape[0] <= 262144):
        from qwen_compact_permutation import CompactDispatch

        hidden, mapping, local_probs = CompactDispatch.apply(hidden_states, dispatcher.local_map, local_probs, count)
        if not getattr(dispatcher, '_qwen_compact_reported', False):
            print(f"QWEN_COMPACT_PERMUTATION rank={os.environ.get('RANK', '?')} active", flush=True)
            dispatcher._qwen_compact_reported = True
    else:
        hidden, local_probs, mapping, _, _ = permute(
            hidden_states,
            dispatcher.local_map,
            probs=local_probs,
            num_out_tokens=count,
            fused=dispatcher.s5000_fused_mapping,
        )
    dispatcher.local_probs = local_probs
    dispatcher.reversed_local_input_permutation_mapping = mapping
    dispatcher.routing_map = None
    if packet is not None and split_cache is not None:
        # Use the final row order consumed by the grouped GEMMs.
        split_cache.publish(counts, dispatcher._qwen_local_splits)
        dispatcher._qwen_local_splits = None
    return hidden, counts, local_probs


def install(*, fused=False, split_cache=None):
    from megatron.core.transformer.moe import token_dispatcher

    cls = token_dispatcher.MoEAllGatherTokenDispatcher
    if os.environ.get('QWEN_LOCAL_ROUTE_PACKETS') == '1':
        from qwen_local_route_packets import install as install_packets

        install_packets(cls, token_dispatcher.gather_from_sequence_parallel_region, keep_splits=split_cache is not None)
    original_dispatch = cls.dispatch_postprocess
    original_combine = cls.combine_preprocess
    compact = os.environ.get('QWEN_COMPACT_PERMUTATION') == '1'
    if compact:
        from transformer_engine.pytorch import permutation as te_permutation

    reported = False

    def dispatch(self, hidden_states, probs):
        nonlocal reported
        self.s5000_fused_mapping = False
        if self.config.moe_permute_fusion or hidden_states.device.type != 'musa':
            if getattr(self, '_qwen_logical_experts', None) is not None:
                raise RuntimeError('Omni expert placement requires the MUSA AllGather permutation')
            return original_dispatch(self, hidden_states, probs)
        if compact:
            # A local row is a subset of the global top-k mask; padding can add more entries.
            self._qwen_compact_permutation = (
                # TE chooses its map ABI on the first native permutation in each process.
                getattr(te_permutation, 'use_musa_kernel', None) is True and self.config.moe_router_topk <= 8
                and not getattr(self.config, 'moe_router_padding_for_fp8', False)
                and not getattr(self.config, 'moe_pad_expert_input_to_capacity', False))
        use_fused = (
            fused and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
            and probs.dtype in (torch.float32, torch.bfloat16) and len(self.local_expert_indices) % 4 == 0
            and hidden_states.shape[-1] % 128 == 0)
        if not reported and os.environ.get('RANK', '0') == '0':
            print(f"QWEN_PERMUTE_REUSE active: AllGather mask+probability permutation, fused={use_fused}", flush=True)
            reported = True
        return dispatch_with_probs(self, hidden_states, probs, token_dispatcher.permute, use_fused, split_cache)

    def combine(self, hidden_states):
        if not getattr(self, 's5000_fused_mapping', False):
            return original_combine(self, hidden_states)
        return token_dispatcher.unpermute(
            hidden_states,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map,
            fused=True,
        )

    cls.dispatch_postprocess = dispatch
    cls.combine_preprocess = combine
    if os.environ.get('QWEN_EP_FANOUT') == '1':
        from qwen_ep_fanout import install_combine
        from qwen_physical_ep import install as install_physical

        if os.environ.get('QWEN_ROUTE_JOIN') == '1':
            from qwen_route_join import install as install_route_join
            install_route_join()
        install_combine(cls)
        install_physical(split_cache=split_cache if os.environ.get('QWEN_FORWARD_SPLITS') == '1' else None)
