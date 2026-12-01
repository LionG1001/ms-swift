#!/usr/bin/env python3
"""Aggregate Megatron-SWIFT non-padding token and wall-time records across ranks."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def summarize_dispatch_hosts(observations):
    groups = []
    for (step, members), per_rank in sorted(observations.items()):
        signatures = {tuple(call["cached"] for call in calls) for calls in per_rank.values()}
        if set(per_rank) != set(members) or len({rank // 8 for rank in members}) != 1 or len(signatures) != 1:
            groups.append({"step": step, "expert_ranks": members, "aligned": False})
            continue
        starts = []
        delays = []
        long_calls = []
        for index, calls in enumerate(zip(*(per_rank[rank] for rank in members), strict=True)):
            if calls[0]["cached"]:
                continue
            first = min(call["start_ns"] for call in calls)
            last = max(calls, key=lambda call: call["start_ns"])
            first_return = min(call["end_ns"] for call in calls)
            slowest = max(call["end_ns"] - call["start_ns"] for call in calls)
            starts.append((last["start_ns"] - first) / 1e6)
            delays.append(slowest / 1e6)
            if slowest >= 50_000_000:
                long_calls.append({
                    "call": index,
                    "latest_rank": members[calls.index(last)],
                    "arrival_skew_ms": starts[-1],
                    "slowest_rank_ms": delays[-1],
                    "latest_arrival_to_first_return_ms": (first_return - last["start_ns"]) / 1e6,
                })
        groups.append({
            "step": step,
            "expert_ranks": members,
            "aligned": True,
            "uncached_calls": len(delays),
            "median_arrival_skew_ms": median(starts) if starts else None,
            "median_slowest_rank_ms": median(delays) if delays else None,
            "long_uncached_calls": long_calls,
        })
    return groups


def summarize(run: Path, warmup: int) -> dict:
    options = (run / "argv.txt").read_text(encoding="utf-8").splitlines()
    args = {option: value for option, value in zip(options, options[1:]) if option.startswith("--")}
    expected = int(args["--train_iters"])
    if not 0 <= warmup < expected:
        raise ValueError("Warmup must be smaller than the number of training steps.")
    source = run / "source.node0.log"
    metadata = source.read_text(encoding="utf-8").splitlines() if source.exists() else []
    num_nodes = next((int(line.split("=", 1)[1]) for line in metadata if line.startswith("QWEN36_NUM_NODES=")), 2)
    if num_nodes < 1:
        raise ValueError("Expected at least one node.")
    world_size = num_nodes * 8
    for node in range(num_nodes):
        if (run / f"launcher.node{node}.exit").read_text().strip() != "0":
            raise ValueError(f"Launcher failed on node {node}")

    ranks = []
    training_logs = []
    datacomp = (run / "model-config.json").is_file()
    trainable_components = defaultdict(int)
    caption_projection = []
    compact_mlp = []
    masked_gdn = []
    masked_attention = []
    dispatch_observations = defaultdict(dict)
    for rank in range(world_size):
        path = run / f"megatron.rank{rank}.jsonl"
        with path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        if not records or records[-1].get("event") != "run_end":
            raise ValueError(f"Missing run-end event on rank {rank}")
        steps = [record for record in records if record.get("event") == "step_end"]
        if [step["step"] for step in steps] != list(range(1, expected + 1)):
            raise ValueError(f"Missing or out-of-order steps on rank {rank}")
        if not all(a["elapsed_ns"] < b["elapsed_ns"] for a, b in zip(steps, steps[1:])):
            raise ValueError(f"Non-monotone timings on rank {rank}")
        ranks.append(steps)
        training_logs.extend(record for record in records if record.get("event") == "log")
        for record in records:
            if datacomp and record.get("event") == "datacomp_parameter_placement":
                if record["parameters"] != record["trainable_parameters"]:
                    raise ValueError(f"Unexpected frozen DataComp parameters on rank {rank}.")
                for component, count in record["trainable_parameters"].items():
                    trainable_components[component] += count
            if record.get("event") == "sparse_caption_projection":
                caption_projection.append(record)
            if record.get("event") == "padding_free_mlp_rows":
                compact_mlp.append(record)
            if record.get("event") == "masked_gdn_rows":
                masked_gdn.append(record)
            if record.get("event") == "attention_backend" and record.get("trimmed_calls"):
                masked_attention.append(record)
            if record.get("event") == "deepep_dispatch_host_timing":
                groups = next(entry for entry in records if entry.get("event") == "parallel_groups")
                members = tuple(sorted(groups["expert_ranks"]))
                dispatch_observations[record["step"], members][rank] = record["calls"]

    def slowest_window(start: int) -> float:
        return max(
            steps[-1]["elapsed_ns"] - (steps[start - 1]["elapsed_ns"] if start else 0) for steps in ranks
        ) / 1e9

    measured = [step for steps in ranks for step in steps[warmup:]]
    effective = [sum(row["input_tokens"] for row in step) for step in zip(*(s[warmup:] for s in ranks))]
    labels = [sum(row["supervised_tokens"] for row in step) for step in zip(*(s[warmup:] for s in ranks))]
    if any(not 0 < target <= source for source, target in zip(effective, labels, strict=True)):
        raise ValueError("Incomplete effective-token or supervision counts")
    finite_metrics = {}
    for key in ("loss", "grad_norm"):
        values = {row["step"]: row[key] for row in training_logs if key in row}
        if set(values) != set(range(1, expected + 1)) or not all(map(math.isfinite, values.values())):
            raise ValueError(f"Missing or non-finite per-step {key}")
        finite_metrics[key] = values
    seconds = slowest_window(warmup)
    tokens = sum(effective)
    token_rate = tokens / seconds
    summary = {
        "world_size": world_size,
        "max_length": int(args["--max_length"]),
        "micro_batch": int(args["--micro_batch_size"]),
        "global_batch": int(args["--global_batch_size"]),
        "expert_parallel": int(args["--expert_model_parallel_size"]),
        "expert_tensor_parallel": int(args["--expert_tensor_parallel_size"]),
        "tensor_parallel": int(args["--tensor_model_parallel_size"]),
        "pipeline_parallel": int(args["--pipeline_model_parallel_size"]),
        "first_measured_step": warmup + 1,
        "measured_steps": expected - warmup,
        "window_seconds": seconds,
        "mean_window_seconds_per_step": seconds / (expected - warmup),
        "global_non_padding_input_tokens": tokens,
        "global_supervised_tokens": sum(labels),
        "global_input_tokens_per_second": token_rate,
        "global_supervised_tokens_per_second": sum(labels) / seconds,
        "median_effective_tokens_per_step": median(effective),
        "mfu_percent_at_500_tflops": 100 * 18e9 * token_rate / (world_size * 500e12),
        "peak_allocated_gib": max(step["peak_allocated_bytes"] for step in measured) / 2**30,
        "peak_reserved_gib": max(step["peak_reserved_bytes"] for step in measured) / 2**30,
        "first_loss": finite_metrics["loss"][1],
        "last_loss": finite_metrics["loss"][expected],
        "last_grad_norm": finite_metrics["grad_norm"][expected],
        "first_to_last_seconds": slowest_window(0),
    }
    if dispatch_observations:
        summary["deepep_dispatch_host"] = summarize_dispatch_hosts(dispatch_observations)
    if all("padded_input_tokens" in record for record in measured):
        padded_tokens = sum(record["padded_input_tokens"] for record in measured)
        if padded_tokens < tokens:
            raise ValueError("Padded input count is smaller than the effective input count")
        summary["global_padded_input_tokens"] = padded_tokens
        summary["global_padded_input_tokens_per_second"] = padded_tokens / seconds
    if datacomp:
        from datacomp_bridge_flops import estimate_model_flops

        length, global_batch = summary["max_length"], summary["global_batch"]
        padded_per_step = length * global_batch
        if (world_size != 16 or (length, global_batch) not in ((4096, 512), (16384, 128))
                or args.get("--mtp_num_layers") != "1"):
            raise ValueError("DataComp requires 16 GPUs, 4K/GBS512 or 16K/GBS128, and one MTP layer.")
        if any(trainable_components[name] <= 0 for name in ("language", "vision", "vision_projection")):
            raise ValueError("Missing trainable language, vision or projection parameters in DataComp logs.")
        for step, rows in enumerate(zip(*ranks), 1):
            if (sum(row["image_count"] for row in rows) != global_batch
                    or sum(row["padded_input_tokens"] for row in rows) != padded_per_step):
                raise ValueError(f"Invalid image or padded sequence count at step {step}.")
        stats = {key: sum(row[key] for row in measured) for key in (
            "image_count", "vision_patch_sum", "vision_patch_squared_sum", "vision_merged_token_sum",
        )}
        flops = estimate_model_flops(
            json.loads((run / "model-config.json").read_text()), padded_tokens=padded_tokens, length=length,
            patches=stats["vision_patch_sum"], patches_squared=stats["vision_patch_squared_sum"],
            merged_tokens=stats["vision_merged_token_sum"], mtp_layers=1,
        )
        per_gpu = flops / seconds / world_size / 1e12
        slowest_step_times = [
            max((rank[index]["elapsed_ns"] - (rank[index - 1]["elapsed_ns"] if index else 0))
                / 1e9 for rank in ranks)
            for index in range(warmup, expected)
        ]
        summary.update(stats, bridge_model_tflops_per_gpu=per_gpu,
                       bridge_mfu_percent_at_500_tflops=per_gpu / 500 * 100,
                       bridge_reference_model_flops=flops,
                       effective_input_fraction=tokens / padded_tokens,
                       median_slowest_rank_step_seconds=median(slowest_step_times),
                       max_slowest_rank_step_seconds=max(slowest_step_times))
        execution_totals = defaultdict(Counter)
        for record in measured:
            for operation, counters in record.get("execution", {}).items():
                execution_totals[operation].update(counters)
        if execution_totals:
            summary["execution_counters_measured_steps"] = {
                operation: dict(counters) for operation, counters in execution_totals.items()
            }
        mtp = {row["step"]: row["mtp_1_loss"] for row in training_logs if "mtp_1_loss" in row}
        if mtp or int(args.get("--mtp_num_layers", "0")):
            if set(mtp) != set(range(1, expected + 1)) or not all(map(math.isfinite, mtp.values())):
                raise ValueError("Missing or non-finite per-step MTP loss")
            summary["first_mtp_loss"], summary["last_mtp_loss"] = mtp[1], mtp[expected]
        if "QWEN36_DATACOMP_SPARSE_HEAD=1" in metadata or caption_projection:
            if len(caption_projection) != world_size // summary["pipeline_parallel"]:
                raise ValueError("Missing sparse caption projection counters on output ranks.")
            expected_rows = expected * padded_per_step
            branches = {}
            for branch in ("main", "mtp"):
                available = sum(record[f"{branch}_available_rows"] for record in caption_projection)
                projected = sum(record[f"{branch}_projected_rows"] for record in caption_projection)
                if available != expected_rows or not 0 < projected <= available:
                    raise ValueError(f"Incomplete sparse {branch} caption projection counters.")
                branches[branch] = {"available_rows": available, "projected_rows": projected,
                                    "projected_row_fraction": projected / available}
            summary["sparse_caption_projection_all_steps"] = branches
        if args.get("--mlp_padding_free") == "true" or compact_mlp:
            available = sum(record["available_rows_per_call"] * record["calls"] for record in compact_mlp)
            compact = sum(record["total_rows"] for record in compact_mlp)
            if len(compact_mlp) != world_size or not 0 < compact < available:
                raise ValueError("Missing or non-compact MoE row observations.")
            summary["sampled_moe_compaction_all_steps"] = {
                "ranks": len(compact_mlp), "available_rows": available,
                "input_rows": compact, "input_row_fraction": compact / available,
            }
        if "QWEN36_DATACOMP_TRIM_GDN=1" in metadata or masked_gdn:
            available = sum(row["available_sequence_rows"] for row in masked_gdn)
            processed = sum(row["kernel_sequence_rows"] for row in masked_gdn)
            if len(masked_gdn) != world_size or not 0 < processed < available:
                raise ValueError("Missing or untrimmed GDN row observations.")
            summary["masked_gdn_all_steps"] = {
                "ranks": len(masked_gdn), "available_rows_on_trimmed_calls": available,
                "kernel_rows_on_trimmed_calls": processed, "kernel_row_fraction": processed / available,
                "trimmed_calls": sum(row["trimmed_calls"] for row in masked_gdn),
                "fallback_calls": sum(row.get("fallback", 0) for row in masked_gdn),
            }
        if "QWEN36_DATACOMP_TRIM_ATTENTION=1" in metadata or masked_attention:
            available = sum(row["available_query_rows"] for row in masked_attention)
            processed = sum(row["kernel_query_rows"] for row in masked_attention)
            if len(masked_attention) != world_size or not 0 < processed < available:
                raise ValueError("Missing or untrimmed DataComp attention observations.")
            summary["masked_attention_all_steps"] = {
                "ranks": len(masked_attention), "available_query_rows_on_trimmed_calls": available,
                "kernel_query_rows_on_trimmed_calls": processed, "kernel_row_fraction": processed / available,
                "trimmed_calls": sum(row["trimmed_calls"] for row in masked_attention),
                "sdpa_calls": sum(row["sdpa"] for row in masked_attention),
                "fallback_calls": sum(row.get("fallback", 0) for row in masked_attention),
            }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    options = parser.parse_args()
    print(json.dumps(summarize(options.run, options.warmup), indent=2, allow_nan=False))
