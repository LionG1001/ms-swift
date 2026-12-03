#!/usr/bin/env python3
"""Verify a packed InsQABench run and calculate MFU from observed segment lengths."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from datacomp_bridge_flops import estimate_model_flops
from summarize_megatron_sft import summarize


PACKED_ATTENTION_PATHS = {
    "sdpa": "packed_sdpa", "fa2-expanded": "packed_fa2_expanded", "fa2-native": "packed_fa2_native",
    "fa3-expanded": "packed_fa3_expanded", "fa3-native": "packed_fa3_native",
}


def worker_setting(run, name, default):
    values = []
    for node in range(2):
        source = run / f"source.node{node}.log"
        entries = [line.split("=", 1)[1] for line in source.read_text().splitlines()
                   if line.startswith(f"{name}=")]
        if len(entries) > 1:
            raise ValueError(f"Duplicate worker setting {name} in {source.name}.")
        values.append(entries[0] if entries and entries[0] != "<unset>" else default)
    if values[0] != values[1]:
        raise ValueError(f"Inconsistent worker setting {name}.")
    return values[0]


def summarize_packed_sft(run):
    argv = (run / "argv.txt").read_text().splitlines()
    args = dict(zip(argv[::2], argv[1::2], strict=True))
    steps = int(args["--train_iters"])
    length = int(args["--packing_length"])
    if args["--packing"] != "true" or length != 16384:
        raise ValueError("Expected 16K packed InsQABench SFT.")
    warmup = steps - 10 if steps >= 20 else min(2, steps - 1)
    result = summarize(run, warmup)
    rows = []
    attention, head = Counter(), Counter()
    deepep = {"deepep": {}, "ace": {}}
    deepep_events = {"deepep_backend": "deepep", "deepep_ace_backend": "ace"}
    stages = defaultdict(list)
    recompute_by_rank = {}
    retained_by_rank = {}
    kkt_by_rank = {}
    mate_forward_by_rank = {}
    gdn_backward_by_rank = {}
    manifest_path = run / "data-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    requested_layers = manifest.get("stage_recompute_layers")
    selective = tuple(map(int, filter(None, worker_setting(run, "QWEN36_SAVE_GDN_LAYERS", "").split(","))))
    retained = (*manifest.get("retained_decoder_layers", ()), *selective)
    uses_mate_prefill = worker_setting(run, "QWEN36_MATE_GDN_PREFILL", "0") == "1"
    uses_packed_backward = worker_setting(run, "QWEN36_FLA_GDN_BWD_TUNE", "0") == "1"
    backend = worker_setting(run, "QWEN36_PACKED_ATTENTION_BACKEND", "sdpa")
    expected_path = PACKED_ATTENTION_PATHS.get(backend)
    if expected_path is None:
        raise ValueError(f"Unknown configured packed attention backend: {backend}.")
    expected_ce_stats = worker_setting(run, "QWEN36_HEAD_RETAIN_CE_STATS", "")
    other_paths = set(PACKED_ATTENTION_PATHS.values()) - {expected_path}
    rejected_attention_keys = other_paths | {"fallback", "packed_varlen_fallback", "packed_fa2_fallback"}
    expected_hits = steps * result["global_batch"] // (result["world_size"] * result["micro_batch"])
    for rank in range(result["world_size"]):
        events = [json.loads(line) for line in (run / f"megatron.rank{rank}.jsonl").read_text().splitlines()]
        step_rows = [row for row in events if row["event"] == "step_end"]
        rows.append(step_rows)
        group = next(row for row in events if row["event"] == "parallel_groups")
        stage = group["pipeline_ranks"].index(rank)
        memory = {
            "rank": rank,
            "peak_allocated_gib": max(row["peak_allocated_bytes"] for row in step_rows) / 2**30,
            "peak_reserved_gib": max(row["peak_reserved_bytes"] for row in step_rows) / 2**30,
        }
        if "allocated_bytes" in step_rows[-1]:
            memory.update(final_allocated_gib=step_rows[-1]["allocated_bytes"] / 2**30,
                          final_reserved_gib=step_rows[-1]["reserved_bytes"] / 2**30)
        stages[stage].append(memory)
        rank_attention = []
        rank_head = []
        for event in events:
            if event["event"] == "attention_backend":
                rank_attention.append(event)
                attention.update({k: v for k, v in event.items() if k != "event"})
            if event["event"] == "sparse_sft_head_backend":
                rank_head.append(event)
                head.update({k: v for k, v in event.items() if k != "event"})
                if manifest.get("tiled_vocab_ce") and event.get("tiled_ce", 0) != event.get("sparse", 0):
                    raise ValueError(f"Tiled cross-entropy was skipped on output rank {rank}.")
            if event["event"] in deepep_events:
                dispatcher = deepep_events[event["event"]]
                deepep[dispatcher][rank] = {op: event.get(op, 0) for op in ("dispatch", "combine")}
            if event["event"] == "stage_recompute":
                if event["stage"] != stage:
                    raise ValueError(f"Recompute stage disagrees with the pipeline group on rank {rank}.")
                recompute_by_rank[rank] = event["layers"]
            if event["event"] == "retained_decoder_layers":
                retained_by_rank[rank] = event["calls_by_layer"]
            if event["event"] == "gdn_kkt_backend":
                kkt_by_rank[rank] = {key: value for key, value in event.items() if key != "event"}
            if event["event"] == "mate_gdn_prefill":
                mate_forward_by_rank[rank] = {key: value for key, value in event.items() if key != "event"}
            if event["event"] == "fla_gdn_backward_tuning":
                gdn_backward_by_rank[rank] = {key: value for key, value in event.items() if key != "event"}
            if event["event"] == "selective_gdn_retention" and tuple(event["layers"]) != selective:
                raise ValueError(f"Unexpected selective GDN layers on rank {rank}.")
        if backend != "sdpa" and (
            len(rank_attention) != 1 or not rank_attention[0].get(expected_path)
            or any(rank_attention[0].get(key, 0) for key in rejected_attention_keys)
        ):
            raise ValueError(f"Expected {backend} without fallback on rank {rank}.")
        if expected_ce_stats == "1" and stage == len(group["pipeline_ranks"]) - 1:
            if len(rank_head) != 1:
                raise ValueError(f"Missing vocabulary projection report on output rank {rank}.")
            saved = rank_head[0].get("ce_stats_saved", 0)
            reused = rank_head[0].get("ce_stats_reused", 0)
            checkpointed = rank_head[0].get("checkpointed_projection", 0)
            if saved != reused or saved < checkpointed:
                raise ValueError(f"CE stats reuse was incomplete on output rank {rank}.")
        if requested_layers and recompute_by_rank.get(rank) != requested_layers[stage]:
            raise ValueError(f"Stage recompute was not confirmed on rank {rank}.")
        if retained and retained_by_rank.get(rank) != {str(layer): expected_hits for layer in retained}:
            raise ValueError(f"Retained decoder activations were not confirmed on rank {rank}.")
        if uses_mate_prefill:
            counts = mate_forward_by_rank.get(rank, {})
            grouped = next((e.get("already_grouped", 0) for e in events if e["event"] == "gdn_grouped_backend"), 0)
            if not grouped or counts.get("mate_forward") != grouped or counts.get("fallback"):
                raise ValueError(f"MATE packed GDN prefill was missing or fell back on rank {rank}: {counts}")
        elif manifest.get("packed_separate_kkt"):
            counts = kkt_by_rank.get(rank, {})
            if not counts.get("separate_packed") or counts.get("native"):
                raise ValueError(f"Packed KKT was missing or fell back on rank {rank}: {counts}")
        if uses_packed_backward:
            counts = gdn_backward_by_rank.get(rank, {})
            if set(counts) != {"wy", "dhu"} or not counts["wy"] or counts["wy"] != counts["dhu"]:
                raise ValueError(f"Tuned GDN backward was missing or fell back on rank {rank}: {counts}")
    if not attention[expected_path] or any(attention[key] for key in rejected_attention_keys):
        raise ValueError(f"Expected the configured packed attention backend: {backend}.")
    if not head["sparse"] or head["native"]:
        raise ValueError("Expected the supervised-token vocabulary projection.")
    if manifest.get("tiled_vocab_ce") and head["tiled_ce"] != head["sparse"]:
        raise ValueError("Expected tiled cross-entropy for all supervised projections.")
    if manifest.get("head_recompute_rows") and not head["checkpointed_projection"]:
        raise ValueError("Expected checkpointed vocabulary projections.")
    if expected_ce_stats == "1" and not head["ce_stats_reused"]:
        raise ValueError("Expected FP32 vocabulary statistics reuse.")
    for group in zip(*rows, strict=True):
        if (sum(row["packed_batches"] for row in group) != result["global_batch"]
                or sum(row["padded_input_tokens"] for row in group) != result["global_batch"] * length):
            raise ValueError("Incomplete packed batch or fixed-length slots.")

    measured = [row for rank in rows for row in rank[warmup:]]
    packs = sum(row["packed_batches"] for row in measured)
    tokens = result["global_non_padding_input_tokens"]
    squared_lengths = sum(row["packed_attention_tokens_squared"] for row in measured)
    model = json.loads((run / "sft-model-config.json").read_text())
    text = model["text_config"]
    query_width = text["num_attention_heads"] * text["head_dim"]
    full_layers = text["layer_types"].count("full_attention")
    flops = estimate_model_flops(model, padded_tokens=tokens, length=length,
                                patches=0, patches_squared=0, merged_tokens=0, mtp_layers=0)
    # Replace the dense attention term with the sum over original query/answer segments.
    flops += 6 * query_width * full_layers * (squared_lengths - tokens * length)
    model_tflops = flops / result["window_seconds"] / result["world_size"] / 1e12
    transport = "alltoall"
    if args["--moe_enable_deepep"] == "true":
        ace = worker_setting(run, "USE_DEEPEP_ACE", "")
        if ace not in ("0", "1"):
            raise ValueError("Missing or invalid DeepEP ACE setting in the node logs.")
        transport = "ace" if ace == "1" else "deepep"
        counts = deepep[transport]
        if len(counts) != result["world_size"] or any(
            row["dispatch"] <= 0 or row["combine"] <= 0 for row in counts.values()
        ):
            raise ValueError(f"{transport} dispatch and combine were not confirmed on all ranks.")
    result.update(
        completed_steps=steps,
        expert_transport=transport,
        expert_transport_calls_by_rank=deepep.get(transport, {}),
        bridge_style_text_model_tflops_per_gpu=model_tflops,
        bridge_style_text_mfu_percent_at_460_tflops=100 * model_tflops / 460,
        bridge_style_text_mfu_percent_at_500_tflops=model_tflops / 5,
        packing_fill_fraction=tokens / (packs * length),
        mean_valid_tokens_per_pack=tokens / packs,
        longest_pack=max(row["longest_pack"] for row in measured),
        longest_attention_segment=max(row["longest_attention_segment"] for row in measured),
        packed_sdpa=attention["packed_sdpa"],
        packed_fa2_expanded=attention["packed_fa2_expanded"],
        packed_fa2_native=attention["packed_fa2_native"],
        packed_fa3_expanded=attention["packed_fa3_expanded"],
        packed_fa3_native=attention["packed_fa3_native"],
        sparse_vocab_projection=dict(head),
        device_memory_by_pipeline_stage=dict(sorted(stages.items())),
        main_grads_dtype=args.get("--main_grads_dtype", "fp32"),
        recompute_method=args["--recompute_method"],
        recompute_layers_by_rank=recompute_by_rank,
        retained_decoder_layers_by_rank=retained_by_rank,
        selective_gdn_layers=selective,
        gdn_kkt_by_rank=kkt_by_rank,
        mate_gdn_prefill_by_rank=mate_forward_by_rank,
        gdn_backward_tuning_by_rank=gdn_backward_by_rank,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(summarize_packed_sft(parser.parse_args().run), indent=2, allow_nan=False))
