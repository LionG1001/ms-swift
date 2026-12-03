"""Fuse the routing-map and probability All-Gathers of the AllGather token dispatcher.

Per MoE layer the dispatcher issues three All-Gathers on the EP group: the bool
routing_map [T,128] (1 MiB), the fp32 probs [T,8] (0.25 MiB) and the bf16 hidden
[T,2048] (32 MiB). The two small ones are pure latency (0.68 ms per call in the
aceparamgrad2 trace, 240 of them per step). This patch packs map and probs into
one fp32 tensor, gathers it once, and splits; the hidden All-Gather is untouched so
the gathered hidden stays contiguous for the permute. The map half is produced
under no_grad (bool input), so the fused gather's ReduceScatter backward only feeds
a gradient to probs.
"""

import torch

_installed = False


def install():
    global _installed
    if _installed:
        return
    from megatron.core.transformer.moe import token_dispatcher
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    dispatcher = token_dispatcher.MoEAllGatherTokenDispatcher
    original = dispatcher.token_dispatch

    def token_dispatch(self, hidden_states, probs):
        if not (self.tp_size > 1 or self.ep_size > 1):
            return original(self, hidden_states, probs)
        routing_map = self.routing_map
        num_experts = routing_map.shape[-1]
        packed = torch.cat([routing_map.to(probs.dtype), probs], dim=1)
        gathered = gather_from_sequence_parallel_region(packed, group=self.tp_ep_group)
        self.routing_map = gathered[:, :num_experts].bool()
        probs = gathered[:, num_experts:]
        hidden_states = gather_from_sequence_parallel_region(hidden_states, group=self.tp_ep_group, use_global_buffer=True)
        return hidden_states, probs

    dispatcher.token_dispatch = token_dispatch
    _installed = True
    if __import__("os").environ.get("RANK", "0") == "0":
        print("QWEN_DISPATCH_FUSE active: routing_map+probs gathered as one tensor per layer", flush=True)
