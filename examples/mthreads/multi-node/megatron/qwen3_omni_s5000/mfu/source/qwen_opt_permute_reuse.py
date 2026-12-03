"""Reuse the AllGather dispatcher's existing permutation for routing probabilities."""

import os


def dispatch_with_probs(self, hidden_states, probs, permute, fused=False):
    self.hidden_shape_before_permute = hidden_states.shape
    experts = slice(self.local_expert_indices[0], self.local_expert_indices[-1] + 1)
    self.local_map = self.routing_map[:, experts].contiguous()
    local_probs = probs[:, experts].contiguous()
    counts = self.local_map.sum(dim=0).long().cpu()
    count = counts.sum().item()
    self.s5000_fused_mapping = fused and count > 0
    hidden, local_probs, mapping, _, _ = permute(
        hidden_states, self.local_map, probs=local_probs,
        num_out_tokens=count, fused=self.s5000_fused_mapping,
    )
    self.local_probs = local_probs
    self.reversed_local_input_permutation_mapping = mapping
    self.routing_map = None
    return hidden, counts, local_probs


def install(*, fused=False):
    import torch
    from megatron.core.transformer.moe import token_dispatcher

    dispatcher = token_dispatcher.MoEAllGatherTokenDispatcher
    original = dispatcher.dispatch_postprocess
    original_combine = dispatcher.combine_preprocess
    reported = False

    def run(self, hidden_states, probs):
        nonlocal reported
        self.s5000_fused_mapping = False
        if self.config.moe_permute_fusion or hidden_states.device.type != "musa":
            return original(self, hidden_states, probs)
        use_fused = (
            fused and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
            and probs.dtype in (torch.float32, torch.bfloat16)
            and len(self.local_expert_indices) % 4 == 0
            and hidden_states.shape[-1] % 128 == 0
        )
        if not reported and os.environ.get("RANK", "0") == "0":
            print(f"QWEN_PERMUTE_REUSE active: AllGather mask+probability permutation, fused={use_fused}", flush=True)
            reported = True
        return dispatch_with_probs(self, hidden_states, probs, token_dispatcher.permute, use_fused)

    def combine(self, hidden_states):
        if not self.s5000_fused_mapping:
            return original_combine(self, hidden_states)
        return token_dispatcher.unpermute(
            hidden_states, self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map, fused=True,
        )

    dispatcher.dispatch_postprocess = run
    dispatcher.combine_preprocess = combine
