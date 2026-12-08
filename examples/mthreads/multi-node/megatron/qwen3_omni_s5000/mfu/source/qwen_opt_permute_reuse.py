"""Reuse the AllGather dispatcher's existing permutation for routing probabilities."""

import os
import time

# Wall time spent inside the per-layer tokens_per_expert device->host sync. Printed every
# 64 calls (one call per MoE layer per micro-batch), so a step of 64 micro-batches x 30
# layers on stage 1 gives one line per step and the total exposed sync time per step.
_SYNC = {"t": 0.0, "n": 0, "max": 0.0}
# Per-expert count imbalance: max/mean over the local experts, aggregated per print window.
_IMB = {"max_ratio": 0.0, "sum_ratio": 0.0, "k": 0}
_TOT = {"t": 0.0, "n": 0}
_LOAD = {}
import json as _json
_DUMP = {"fh": open(os.environ.get("QWEN_COUNTS_DUMP_PATH", "/tmp") + "/counts.rank" + os.environ.get("RANK", "0") + ".jsonl", "w"), "n": 0}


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
    _cf = counts.float()
    if _cf.numel() > 1 and _cf.mean() > 0:
        _IMB["max_ratio"] = max(_IMB["max_ratio"], float(_cf.max() / _cf.mean()))
        _IMB["sum_ratio"] += float(_cf.sum() / (_cf.mean() * _cf.numel()))
        _IMB["k"] += 1
    # QWEN_COUNTS_DUMP=1: write this call's per-expert counts so probe_routing_stability.py can
    # measure the variance across micro-batches (if it is ~0, m_splits can be reused across the
    # micro-batches of a step and the host sync happens once per layer per step, not per call).
    if os.environ.get("QWEN_COUNTS_DUMP", "0") == "1" and os.environ.get("RANK", "0") == "0":
        _DUMP["fh"].write(_json.dumps({"layer": id(self), "counts": [int(v) for v in counts.tolist()]}) + "\n")
        _DUMP["fh"].flush()
        _DUMP["n"] += 1
    # Per-rank load of the EP group: the node-internal collectives spend most of their time
    # waiting (8 MB AllGather: fastest call 105 us, p50 1165 us), which is ranks arriving at
    # different times. This prints each rank's own pair total so the spread can be read off.
    _LOAD["pairs"] = _LOAD.get("pairs", 0) + int(count)
    _LOAD["n"] = _LOAD.get("n", 0) + 1
    if _LOAD["n"] % 256 == 0:
        print(f"QWEN_RANK_LOAD rank={os.environ.get('RANK', '?')} ep_rank={getattr(self, 'ep_rank', '?')} "
              f"avg_pairs_per_call={_LOAD['pairs'] / _LOAD['n']:.0f} calls={_LOAD['n']}", flush=True)
        _LOAD["pairs"] = 0
        _LOAD["n"] = 0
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
        _imb = _IMB["sum_ratio"] / max(_IMB["k"], 1)
        print(f"QWEN_DISP_STATS calls={_SYNC['n']} dispatch_total_avg={_TOT['t'] / _TOT['n'] * 1000:.2f}ms "
              f"sync_avg={_SYNC['t'] / _SYNC['n'] * 1000:.2f}ms sync_max={_SYNC['max'] * 1000:.1f}ms "
              f"count_max_over_mean={_IMB['max_ratio']:.2f} count_sum_imbalance={_imb:.3f}",
              flush=True)
        _IMB["max_ratio"] = 0.0
        _IMB["sum_ratio"] = 0.0
        _IMB["k"] = 0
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
