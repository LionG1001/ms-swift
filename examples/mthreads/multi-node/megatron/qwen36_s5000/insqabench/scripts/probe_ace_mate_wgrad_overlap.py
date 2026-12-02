#!/usr/bin/env python3
"""Compare direct MATE wgrad and dispatch-backward overlap on one 16K EP8 ACE group."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--prefix", action="store_true", help="Use the training TE prefix remap.")
    args = parser.parse_args()
    if os.environ.get("USE_DEEPEP_ACE") != "1" or os.environ.get("DEEPEP_ACE_NUM_BUFFERS") != "1":
        parser.error("The probe requires single-buffer DeepEP ACE.")
    if os.environ.get("WORLD_SIZE") != "8" or os.environ.get("LOCAL_WORLD_SIZE") != "8":
        parser.error("Launch eight ranks on one node.")

    import musa_patch  # noqa: F401
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer import TransformerConfig
    from megatron.core.transformer.moe import fused_a2a
    from megatron.core.transformer.moe.moe_layer import (
        _RecordExpertDgradCompletion,
        _RegisterDelayedWgradForExperts,
    )
    from megatron.core.transformer.moe.token_dispatcher import MoEFlexTokenDispatcher
    from torch.profiler import ProfilerActivity, profile, record_function
    from transformer_engine.pytorch import GroupedLinear

    from megatron_mate_wgrad import enable_mate_wgrad
    from megatron_weighted_swiglu import weighted_swiglu

    device = torch.device("musa", int(os.environ["LOCAL_RANK"]))
    torch.musa.set_device(device)
    dist.init_process_group(backend="mccl")
    mpu.initialize_model_parallel(expert_model_parallel_size=8, expert_tensor_parallel_size=1)
    rank = mpu.get_expert_model_parallel_rank()
    torch.manual_seed(20261130 + rank)
    torch.musa.manual_seed_all(20261130 + rank)

    tokens, width, topk, experts = 16384, 2048, 8, 256
    local_experts = experts // 8
    mate_hits = enable_mate_wgrad(direct_only=True)
    prefix_hits = None
    if args.prefix:
        from megatron_te_permutation_prefix import enable_te_permutation_prefix

        prefix_hits = enable_te_permutation_prefix(verify_first_call=True)
    config = TransformerConfig(
        num_layers=1, hidden_size=width, num_attention_heads=16, expert_model_parallel_size=8,
        expert_tensor_parallel_size=1, num_moe_experts=experts, moe_router_topk=topk,
        moe_grouped_gemm=True, moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="deepep",
        moe_permute_fusion=True, moe_router_dtype="fp32", params_dtype=torch.bfloat16, bf16=True,
    )
    dispatcher = MoEFlexTokenDispatcher(
        local_experts, list(range(rank * local_experts, (rank + 1) * local_experts)),
        config, ProcessGroupCollection.use_mpu_process_groups(),
    )

    class Experts(torch.nn.Module):
        def __init__(self, defer):
            super().__init__()
            common = dict(
                num_gemms=local_experts, fuse_wgrad_accumulation=True, bias=False,
                params_dtype=torch.bfloat16, device=device, delay_wgrad_compute=defer,
            )
            self.fc1 = GroupedLinear(in_features=width, out_features=1024, **common)
            self.fc2 = GroupedLinear(in_features=512, out_features=width, **common)
            self.wgrad_calls = 0
            self._delayed_wgrad_event = torch.musa.Event() if defer else None
            self._delayed_wgrad_stream = torch.musa.Stream(device=device) if defer else None
            for projection in (self.fc1, self.fc2):
                weights = list(projection.parameters())
                main_grad = weights[0].new_zeros((len(weights), *weights[0].shape))
                for weight, slot in zip(weights, main_grad.unbind(), strict=True):
                    weight.main_grad = slot

        def backward_dw(self, *, routed_experts, shared_experts):
            assert routed_experts and not shared_experts
            assert torch.musa.current_stream() == self._delayed_wgrad_stream
            with record_function("qwen36/overlap_mate_backward_dw"):
                self.fc2.backward_dw()
                self.fc1.backward_dw()
            self.wgrad_calls += 1

    eager = Experts(False)
    delayed = Experts(True)
    delayed.load_state_dict(eager.state_dict())

    position = torch.arange(tokens, device=device, dtype=torch.int64).unsqueeze(1)
    column = torch.arange(topk, device=device, dtype=torch.int64).unsqueeze(0)
    destination = (position + column + rank).remainder(8)
    local_slot = (position // 8 * 13 + column * 17 + rank * 7).remainder(local_experts)
    expert_ids = destination * local_experts + local_slot
    routing = torch.zeros((tokens, experts), device=device, dtype=torch.bool).scatter_(1, expert_ids, True)
    weights = torch.arange(1, 1 + topk, device=device, dtype=torch.float32).expand(tokens, -1)
    weights = (weights / weights[0].sum()).contiguous()

    def sample(std):
        return torch.empty((tokens, width), device=device, dtype=torch.bfloat16).normal_(std=std)

    batches = [(sample(0.1), sample(0.01)) for _ in range(2)]

    def run(module, *, defer, verify=False):
        for weight in module.parameters():
            weight.main_grad.zero_()
            weight.grad = None
        dist.barrier()
        begin = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        begin.record()
        examples = []
        start_calls = module.wgrad_calls
        for i, (source, dy) in enumerate(batches):
            x = source.detach().requires_grad_()
            route_weights = weights.detach().requires_grad_()
            probs = route_weights.new_zeros((tokens, experts)).scatter(1, expert_ids, route_weights)
            hidden, probs = dispatcher.dispatch_preprocess(x, routing, probs)
            if defer:
                hidden = _RegisterDelayedWgradForExperts.apply(module, hidden)
            received, received_probs = dispatcher.token_dispatch(hidden, probs)
            if defer:
                received = _RecordExpertDgradCompletion.apply(module._delayed_wgrad_event, received)
            local, counts, local_probs = dispatcher.dispatch_postprocess(received, received_probs)
            splits = counts.tolist()
            assert splits == [topk * tokens // local_experts] * local_experts, splits
            assert received.shape == (8 * tokens, width), received.shape
            output = module.fc1(local, splits, is_first_microbatch=i == 0)
            output = weighted_swiglu(output, local_probs.reshape(-1, 1))
            output = module.fc2(output, splits, is_first_microbatch=i == 0)
            output = dispatcher.token_combine(dispatcher.combine_preprocess(output))
            output = dispatcher.combine_postprocess(output)
            output.backward(dy)
            if verify:
                examples.extend((output.detach(), x.grad, route_weights.grad))
        end.record()
        end.synchronize()
        assert getattr(fused_a2a._buffer, "use_ace", False), "DeepEP did not select ACE."
        assert module.wgrad_calls - start_calls == (len(batches) if defer else 0)
        return begin.elapsed_time(end), examples

    def relative_l2(actual, expected):
        actual, expected = actual.float(), expected.float()
        return float((actual - expected).norm() / expected.norm().clamp_min(1e-20))

    projections = ("mate_fc1_direct", "mate_fc2_direct")
    _, expected = run(eager, defer=False, verify=True)
    eager_hits = {key: mate_hits[key] for key in projections}
    _, actual = run(delayed, defer=True, verify=True)
    delayed_hits = {key: mate_hits[key] - eager_hits[key] for key in projections}
    errors = [relative_l2(a, b) for a, b in zip(actual, expected, strict=True)]
    errors_by_projection = {}
    populated_gradients = []
    for name in ("fc1", "fc2"):
        actual_weights = getattr(delayed, name).parameters()
        expected_weights = getattr(eager, name).parameters()
        errors_by_projection[name] = max(
            relative_l2(a.main_grad, b.main_grad) for a, b in zip(actual_weights, expected_weights, strict=True)
        )
        populated_gradients.append(torch.count_nonzero(next(getattr(delayed, name).parameters()).main_grad).item() > 0)
    direct_paths = set(eager_hits.values()) == set(delayed_hits.values()) == {len(batches)}
    if prefix_hits is not None and not (prefix_hits["verified"] and prefix_hits["prefix"]):
        raise RuntimeError(f"Training prefix remap was not observed on rank {rank}: {prefix_hits}.")
    local_valid = direct_paths and all(populated_gradients) and all(
        0 <= error < 0.01 for error in errors + list(errors_by_projection.values())
    )
    valid = torch.tensor([int(local_valid)], device=device, dtype=torch.int32)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
        raise RuntimeError(
            f"EP8 validation failed: {rank=}, {errors=}, {errors_by_projection=}, "
            f"{populated_gradients=}, {eager_hits=}, {delayed_hits=}"
        )
    del actual, expected

    timings = {"eager": [], "delayed": []}
    modes = (("eager", eager, False), ("delayed", delayed, True))
    for trial in range(8):
        for name, model, defer in modes if trial % 2 == 0 else reversed(modes):
            timings[name].append(run(model, defer=defer)[0])
    metrics = {
        "rank": rank, "samples_per_microbatch": 1, "tokens_per_microbatch": tokens,
        "prefix_hits": dict(prefix_hits) if prefix_hits is not None else None,
        "expert_rows_per_microbatch": topk * tokens, "experts_per_rank": local_experts,
        "ace_buffer": True, "deferred_wgrad_calls_before_trace": delayed.wgrad_calls,
        "eager_mate_hits_per_validation": eager_hits, "delayed_mate_hits_per_validation": delayed_hits,
        "output_input_router_relative_l2": errors, "wgrad_relative_l2_by_projection": errors_by_projection,
        "two_microbatches_ms": timings,
        "median_two_microbatches_ms": {name: median(values) for name, values in timings.items()},
    }
    with (args.output / f"rank{rank}.json").open("x") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)
    print(json.dumps(metrics, allow_nan=False), flush=True)
    if args.trace:
        for name, module, defer in (("eager", eager, False), ("delayed", delayed, True)):
            context = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]) if rank == 0 else nullcontext()
            with context as profiler:
                run(module, defer=defer)
            if profiler is not None:
                profiler.export_chrome_trace(str(args.output / f"rank0-{name}.json"))
    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
