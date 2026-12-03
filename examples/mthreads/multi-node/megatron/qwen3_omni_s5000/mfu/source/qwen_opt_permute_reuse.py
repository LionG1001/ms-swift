"""Reuse the AllGather dispatcher's existing permutation for routing probabilities."""

import os
import time

# Wall time spent inside the per-layer tokens_per_expert device->host sync. Printed every
# 64 calls (one call per MoE layer per micro-batch), so a step of 64 micro-batches x 30
# layers on stage 1 gives one line per step and the total exposed sync time per step.
_SYNC = {"t": 0.0, "n": 0, "max": 0.0}
_TOT = {"t": 0.0, "n": 0}


def dispatch_with_probs(self, hidden_states, probs, permute, fused=False):
    _t_entry = time.perf_counter()
    self.hidden_shape_before_permute = hidden_states.shape
    experts = slice(self.local_expert_indices[0], self.local_expert_indices[-1] + 1)
    self.local_map = self.routing_map[:, experts].contiguous()
    local_probs = probs[:, experts].contiguous()
    _t0 = time.perf_counter()
    counts = self.local_map.sum(dim=0).long().cpu()
    count = counts.sum().item()
    _dt = time.perf_counter() - _t0
    _SYNC["t"] += _dt
    _SYNC["n"] += 1
    _SYNC["max"] = max(_SYNC["max"], _dt)
    self.s5000_fused_mapping = fused and count > 0
    hidden, local_probs, mapping, _, _ = permute(
        hidden_states, self.local_map, probs=local_probs,
        num_out_tokens=count, fused=self.s5000_fused_mapping,
    )
    self.local_probs = local_probs
    self.reversed_local_input_permutation_mapping = mapping
    self.routing_map = None
    _tot = time.perf_counter() - _t_entry
    _TOT["t"] += _tot
    _TOT["n"] += 1
    if _SYNC["n"] % 64 == 0 and os.environ.get("LOCAL_RANK", "0") == "0":
        print(f"QWEN_DISP_STATS calls={_SYNC['n']} dispatch_total_avg={_TOT['t'] / _TOT['n'] * 1000:.2f}ms "
              f"sync_avg={_SYNC['t'] / _SYNC['n'] * 1000:.2f}ms sync_max={_SYNC['max'] * 1000:.1f}ms",
              flush=True)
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
