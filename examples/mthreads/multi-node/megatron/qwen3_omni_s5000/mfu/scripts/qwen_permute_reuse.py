"""Reuse the AllGather dispatcher's permutation for activations and routing weights."""

import os

import torch


def local_expert_columns(dispatcher, values):
    logical_ids = getattr(dispatcher, "_qwen_logical_experts", None)
    if logical_ids is None:
        indices = dispatcher.local_expert_indices
        return values[:, indices[0]:indices[-1] + 1].contiguous()
    index = dispatcher._qwen_logical_expert_index
    if index is None or index.device != values.device:
        index = torch.tensor(logical_ids, dtype=torch.long, device=values.device)
        dispatcher._qwen_logical_expert_index = index
    return values.index_select(1, index)


def dispatch_with_probs(dispatcher, hidden_states, probs, permute, use_fused):
    dispatcher.hidden_shape_before_permute = hidden_states.shape
    dispatcher.local_map = local_expert_columns(dispatcher, dispatcher.routing_map)
    local_probs = local_expert_columns(dispatcher, probs)
    mate_batch = getattr(dispatcher, "_qwen_mate_batch", None)
    if mate_batch is not None and mate_batch.reverse:
        dispatcher.local_map = dispatcher.local_map.flip(1)
        local_probs = local_probs.flip(1)
    if mate_batch is None:
        counts = dispatcher.local_map.sum(dim=0).cpu()
    else:
        mate_batch.device_counts = dispatcher.local_map.sum(dim=0, dtype=torch.int32)
        counts = mate_batch.device_counts.cpu().long()
    count = counts.sum().item()
    dispatcher.s5000_fused_mapping = use_fused and count > 0
    hidden, local_probs, mapping, _, _ = permute(
        hidden_states, dispatcher.local_map, probs=local_probs,
        num_out_tokens=count, fused=dispatcher.s5000_fused_mapping,
    )
    dispatcher.local_probs = local_probs
    dispatcher.reversed_local_input_permutation_mapping = mapping
    dispatcher.routing_map = None
    return hidden, counts, local_probs


def install(*, fused=False):
    from megatron.core.transformer.moe import token_dispatcher

    cls = token_dispatcher.MoEAllGatherTokenDispatcher
    original_dispatch = cls.dispatch_postprocess
    original_combine = cls.combine_preprocess
    reported = False

    def dispatch(self, hidden_states, probs):
        nonlocal reported
        self.s5000_fused_mapping = False
        if self.config.moe_permute_fusion or hidden_states.device.type != "musa":
            if getattr(self, "_qwen_logical_experts", None) is not None:
                raise RuntimeError("Omni expert placement requires the MUSA AllGather permutation")
            return original_dispatch(self, hidden_states, probs)
        use_fused = (
            fused and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
            and probs.dtype in (torch.float32, torch.bfloat16)
            and len(self.local_expert_indices) % 4 == 0
            and hidden_states.shape[-1] % 128 == 0
        )
        if not reported and os.environ.get("RANK", "0") == "0":
            print(f"QWEN_PERMUTE_REUSE active: AllGather mask+probability permutation, fused={use_fused}",
                  flush=True)
            reported = True
        return dispatch_with_probs(self, hidden_states, probs, token_dispatcher.permute, use_fused)

    def combine(self, hidden_states):
        if not getattr(self, "s5000_fused_mapping", False):
            return original_combine(self, hidden_states)
        return token_dispatcher.unpermute(
            hidden_states, self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map, fused=True,
        )

    cls.dispatch_postprocess = dispatch
    cls.combine_preprocess = combine
