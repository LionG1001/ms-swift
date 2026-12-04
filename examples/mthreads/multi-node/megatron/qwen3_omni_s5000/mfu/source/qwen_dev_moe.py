"""Device-offset MoE for Megatron 0.19 + TE on MUSA: remove the per-layer host sync.

Background: the AllGather token dispatcher does
    counts = local_map.sum(dim=0).long().cpu(); num_out_tokens = counts.sum().item()
on every MoE layer of every micro-batch. Measured cost: 12.2 ms per call
(1152 calls per step on stage 0, 1920 on stage 1) because the .cpu() drains the GPU
queue; that is the dominant reason for the 19-22% GPU idle in the stage traces.

This patch removes the sync on both sides:
  * counts stay on the device (sum(dtype=int32));
  * the permute is called with a static upper bound for its output size (TE's fused
    kernel writes only the actual rows; probe_permute_upper.py verified the first
    `total` rows, the probs and the row_id_map are identical, and the mapping only
    points into [0, total));
  * the expert GEMMs use torch._grouped_mm with a device-side cumulative offset
    (probe_grouped_mm*.py verified exactness against per-expert loops, acceptance of
    TE's [G, out, in] weight transposed view, autograd support for both operands, and
    fwd+bwd 3.27/2.68 ms for fc1/fc2).

Enable with QWEN_DEV_MOE=1. The fallback path (host counts) stays intact when the flag
is off or when tokens_per_expert arrives on the CPU.
"""
import os

import torch

_STATS = {"calls": 0}


def _device_offsets(counts):
    return torch.cumsum(counts, dim=0).to(torch.int32)


def install():
    if os.environ.get("QWEN_DEV_MOE", "0") != "1":
        return

    from megatron.core.transformer.moe import experts

    original_forward = experts.TEGroupedMLP.forward
    reported = False

    def forward(
        self,
        permuted_local_hidden_states,
        tokens_per_expert,
        permuted_probs,
        output_buffer=None,
        grad_input_buffer=None,
    ):
        nonlocal reported
        device_counts = (
            torch.is_tensor(tokens_per_expert)
            and tokens_per_expert.device.type != "cpu"
            and output_buffer is None
            and grad_input_buffer is None
        )
        if not device_counts:
            return original_forward(
                self, permuted_local_hidden_states, tokens_per_expert, permuted_probs,
                output_buffer, grad_input_buffer,
            )
        if not reported and os.environ.get("RANK", "0") == "0":
            print("QWEN_DEV_MOE active: expert GEMM via torch._grouped_mm (device offsets)", flush=True)
            reported = True

        counts = tokens_per_expert.to(torch.int32)
        offs = _device_offsets(counts)
        x = permuted_local_hidden_states

        w1 = self.linear_fc1.weight                     # [G, 2*ffn, hidden]
        h = torch._grouped_mm(x, w1.transpose(1, 2), offs=offs)
        up, gate = h.chunk(2, dim=-1)                   # Megatron SwiGLU: up * silu(gate)
        act = up * torch.nn.functional.silu(gate)

        w2 = self.linear_fc2.weight                     # [G, hidden, ffn]
        out = torch._grouped_mm(act, w2.transpose(1, 2), offs=offs)
        _STATS["calls"] += 1
        return out, None

    experts.TEGroupedMLP.forward = forward

    # Dispatcher: keep the counts on the device and use a static upper bound for the permute.
    from megatron.core.transformer.moe import token_dispatcher

    dispatcher = token_dispatcher.MoEAllGatherTokenDispatcher
    original_dispatch = getattr(dispatcher, "dispatch_postprocess", None)
    if original_dispatch is None:
        return
    topk = 8

    def dispatch_postprocess(self, hidden_states, probs):
        # mirrors qwen_opt_permute_reuse.dispatch_with_probs, but without the .cpu()
        self.hidden_shape_before_permute = hidden_states.shape
        experts_slice = slice(self.local_expert_indices[0], self.local_expert_indices[-1] + 1)
        self.local_map = self.routing_map[:, experts_slice].contiguous()
        local_probs = probs[:, experts_slice].contiguous()
        counts = self.local_map.sum(dim=0, dtype=torch.int32)
        upper = hidden_states.shape[0] * int(getattr(self.config, "moe_router_topk", topk))
        hidden, local_probs, mapping, _, _ = token_dispatcher.permute(
            hidden_states, self.local_map, probs=local_probs,
            num_out_tokens=upper, fused=True,
        )
        self.local_probs = local_probs
        self.reversed_local_input_permutation_mapping = mapping
        self.routing_map = None
        if os.environ.get("RANK", "0") == "0" and _STATS["calls"] == 1:
            print(f"QWEN_DEV_MOE dispatch: permute upper={upper} (no host sync)", flush=True)
        return hidden, counts, local_probs

    dispatcher.dispatch_postprocess = dispatch_postprocess
