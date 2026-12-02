#!/usr/bin/env python3
"""Compare grouped and fused-gate FLA on captured packed GDN inputs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from probe_packed_kkt import load_gdn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--variant", choices=("grouped", "grouped_fused_decay"), default="grouped")
    parser.add_argument("--reference-grouped", action="store_true",
                        help="Compare the alternative with standard 64-token grouped FLA.")
    parser.add_argument("--chunk-size", type=int, choices=(16, 32, 64), default=64)
    parser.add_argument("--state-v-first", action="store_true")
    args = parser.parse_args()

    from megatron_musa_stream_autotune import use_musa_stream_autotune

    use_musa_stream_autotune()
    import musa_patch  # noqa: F401
    import torch
    import fla.ops.gated_delta_rule.chunk as gdn
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
    from benchmark_fla import enable_fla_gated_rmsnorm, enable_fla_grouped_gdn, enable_fla_separate_kkt

    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    hidden_cpu, offsets = capture["hidden"], capture["cu_seqlens"]
    if (
        hidden_cpu.shape != (1, 16384, 2048) or hidden_cpu.dtype != torch.bfloat16
        or offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64)
        or offsets.numel() < 3 or int(offsets[0]) != 0 or int(offsets[-1]) != 16384
        or not bool((offsets.diff() > 0).all())
    ):
        raise ValueError("Expected a captured BF16 16K pack and its original segment offsets.")

    device = torch.device("musa", args.device)
    torch.musa.set_device(device)
    layer = load_gdn(args.model, capture["layer"], device)
    hidden = hidden_cpu.to(device).requires_grad_()
    cu = offsets.to(device)
    generator = torch.Generator().manual_seed(20261202)
    output_gradient = torch.randn(hidden.shape, dtype=hidden.dtype, generator=generator).to(device)
    parameters = (hidden, *layer.parameters())
    names = ("output", "hidden_grad", *(name for name, _ in layer.named_parameters()))

    original_forward = Qwen3_5MoeGatedDeltaNet.forward
    original_kkt = gdn.chunk_gated_delta_rule_fwd_intra
    restore_norm = enable_fla_gated_rmsnorm(lambda event: None)
    kkt_counts = enable_fla_separate_kkt(packed=True)
    separate_kkt = gdn.chunk_gated_delta_rule_fwd_intra
    variant = args.variant
    baseline = original_forward
    if args.reference_grouped:
        enable_fla_grouped_gdn(packed=True)
        baseline = Qwen3_5MoeGatedDeltaNet.forward
        Qwen3_5MoeGatedDeltaNet.forward = original_forward
    counters = {
        variant: enable_fla_grouped_gdn(
            packed=True, fuse_decay=variant.endswith("fused_decay"),
            packed_chunk_size=args.chunk_size, packed_state_v_first=args.state_v_first,
        )
    }
    variants = {"baseline": baseline, variant: Qwen3_5MoeGatedDeltaNet.forward}
    qk_head_counts = {name: set() for name in variants}
    chunk_sizes = {name: set() for name in variants}

    def evaluate(path):
        Qwen3_5MoeGatedDeltaNet.forward = variants[path]

        def observe_heads(k, *args, **kwargs):
            qk_head_counts[path].add(k.shape[-2])
            chunk_sizes[path].add(kwargs.get("chunk_size", args[4] if len(args) > 4 else 64))
            return separate_kkt(k, *args, **kwargs)

        gdn.chunk_gated_delta_rule_fwd_intra = observe_heads
        output = layer(hidden_states=hidden, cu_seq_lens_q=cu)
        return output.detach(), *torch.autograd.grad(output, parameters, output_gradient)

    def cpu_result(variant):
        return tuple(tensor.detach().cpu().float() for tensor in evaluate(variant))

    threshold = 0.02
    errors, timing, failed = {}, {}, {}
    try:
        expected = cpu_result("baseline")
        valid = ["baseline"]
        for variant, counters_for_variant in counters.items():
            actual = cpu_result(variant)
            differences = {}
            for name, left, right in zip(names, expected, actual, strict=True):
                delta = right - left
                differences[name] = {
                    "relative_l2": float(delta.norm() / left.norm().clamp_min(1e-12)),
                    "max_abs": float(delta.abs().max()),
                }
            errors[variant] = differences
            if any(not all(map(math.isfinite, x.values())) or x["relative_l2"] > threshold
                   for x in differences.values()):
                failed[variant] = "numerics"
            elif qk_head_counts["baseline"] != {16 if args.reference_grouped else 32} or qk_head_counts[variant] != {16}:
                failed[variant] = "unexpected Q/K head counts"
            elif chunk_sizes["baseline"] != {64} or chunk_sizes[variant] != {args.chunk_size}:
                failed[variant] = "unexpected execution chunk size"
            elif not counters_for_variant["grouped_packed"]:
                failed[variant] = "packed grouped route not observed"
            elif variant.endswith("fused_decay") and not counters_for_variant["fused_decay"]:
                failed[variant] = "fused gate not observed"
            else:
                valid.append(variant)
            del actual
        del expected

        for _ in range(2):
            for variant in valid:
                evaluate(variant)
        samples = {variant: [] for variant in valid}
        peaks = dict.fromkeys(valid, 0)
        for i in range(9):
            for variant in valid if i % 2 == 0 else reversed(valid):
                begin, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
                previous = torch.musa.memory_allocated()
                torch.musa.reset_peak_memory_stats()
                begin.record()
                result = evaluate(variant)
                end.record()
                end.synchronize()
                samples[variant].append(begin.elapsed_time(end))
                peaks[variant] = max(peaks[variant], torch.musa.max_memory_allocated() - previous)
                del result
        timing = {
            variant: {"device_ms": values, "median_ms": median(values), "peak_extra_bytes": peaks[variant]}
            for variant, values in samples.items()
        }
    finally:
        Qwen3_5MoeGatedDeltaNet.forward = original_forward
        gdn.chunk_gated_delta_rule_fwd_intra = original_kkt
        restore_norm()

    if not kkt_counts["separate_packed"] or kkt_counts["native"]:
        raise RuntimeError(f"Packed KKT was not used in every variant: {kkt_counts}.")
    print(json.dumps({
        "shape": list(hidden_cpu.shape), "segment_lengths": offsets.diff().tolist(),
        "layer": capture["layer"], "relative_tolerance": threshold,
        "timings": timing, "errors": errors, "failed": failed,
        "counters": {name: dict(rows) for name, rows in counters.items()},
        "kkt_counts": dict(kkt_counts),
        "qk_heads": {name: sorted(heads) for name, heads in qk_head_counts.items()},
        "chunk_sizes": {name: sorted(sizes) for name, sizes in chunk_sizes.items()},
        "state_v_first": args.state_v_first,
    }, allow_nan=False, indent=2))
    if len(timing) == 1:
        raise SystemExit("No candidate passed packed GDN validation.")


if __name__ == "__main__":
    main()
