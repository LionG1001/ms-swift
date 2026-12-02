#!/usr/bin/env python3
"""Measure a fused FP32 GDN gate-gradient reduction and packed reverse scan."""

import argparse
import json
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_gradient_scan(
    PARTIALS, AUX, SEGMENTS, CHUNKS, OUT,
    T: tl.constexpr, H: tl.constexpr, PARTS: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
):
    chunk = tl.program_id(0)
    sequence = tl.load(CHUNKS + 2 * chunk).to(tl.int32)
    within_sequence = tl.load(CHUNKS + 2 * chunk + 1).to(tl.int32)
    start = tl.load(SEGMENTS + sequence).to(tl.int32)
    stop = tl.load(SEGMENTS + sequence + 1).to(tl.int32)
    row = start + within_sequence * BT + tl.arange(0, BT)
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    element = row[:, None] * H + head[None, :]
    valid = (row[:, None] < stop) & (head[None, :] < H)

    grad = tl.load(PARTIALS + element, valid, 0)
    for part in tl.static_range(1, PARTS):
        grad += tl.load(PARTIALS + part * T * H + element, valid, 0)
    grad += tl.load(AUX + element, valid, 0)

    # Match the FLA scalar reverse scan identity while processing adjacent heads together.
    cumulative = tl.cumsum(grad, axis=0)
    total = tl.sum(grad, axis=0)
    tl.store(OUT + element, -cumulative + total[None, :] + grad, valid)


def gate_gradient_scan(partials, aux, offsets, chunk_ids, *, head_tile=4):
    parts, batch, length, heads = partials.shape
    if (
        (batch, length, heads) != (1, 16384, 32) or parts not in (1, 2, 4)
        or aux.shape != partials.shape[1:]
        or partials.dtype != torch.float32 or aux.dtype != torch.float32
        or partials.device.type != "musa" or head_tile not in (4, 8)
        or not all(x.device == partials.device and x.is_contiguous() for x in (partials, aux, offsets, chunk_ids))
    ):
        raise ValueError("Expected contiguous FP32 gradients from a 16K packed GDN.")
    output = torch.empty_like(aux)
    _gate_gradient_scan[(len(chunk_ids), triton.cdiv(heads, head_tile))](
        partials, aux, offsets, chunk_ids, output, length, heads, parts, 64, head_tile, num_warps=4
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    from megatron_musa_stream_autotune import use_musa_stream_autotune

    use_musa_stream_autotune()
    from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices

    lengths = json.loads(args.lengths.read_text())
    if sum(lengths) != 16384 or any(length <= 0 for length in lengths):
        raise ValueError("Expected the exact captured positive segment lengths for one 16K pack.")
    device = torch.device("musa", args.device)
    torch.musa.set_device(device)
    offsets = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64, device=device)
    chunk_ids = prepare_chunk_indices(offsets, 64)
    torch.manual_seed(20261202)

    results = {}
    for parts in (1, 2, 4):
        partials = torch.randn((parts, 1, 16384, 32), dtype=torch.float32).to(device)
        aux = torch.randn((1, 16384, 32), dtype=torch.float32).to(device)

        def baseline():
            return chunk_local_cumsum(
                partials.sum(0).add_(aux), chunk_size=64, reverse=True, cu_seqlens=offsets,
                chunk_indices=chunk_ids,
            )

        def fused4():
            return gate_gradient_scan(partials, aux, offsets, chunk_ids, head_tile=4)

        def fused8():
            return gate_gradient_scan(partials, aux, offsets, chunk_ids, head_tile=8)

        candidates = {"baseline": baseline, "fused4": fused4, "fused8": fused8}
        expected = baseline().cpu()
        errors = {}
        for key, candidate in candidates.items():
            delta = candidate().cpu() - expected
            errors[key] = {
                "relative_l2": float(delta.norm() / expected.norm()),
                "max_abs": float(delta.abs().max()),
            }
            if not torch.isfinite(delta).all() or errors[key]["relative_l2"] > 2e-6:
                raise ValueError(f"Gate gradient mismatch for {parts} partials and {key}: {errors[key]}")
        samples = {key: [] for key in candidates}
        labels = list(candidates)
        for trial in range(24):
            for key in labels[trial % len(labels):] + labels[:trial % len(labels)]:
                begin, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
                begin.record()
                value = candidates[key]()
                end.record()
                end.synchronize()
                samples[key].append(begin.elapsed_time(end))
                del value
        results[str(parts)] = {
            key: {**errors[key], "median_ms": median(rows), "device_ms": rows}
            for key, rows in samples.items()
        }
    print(json.dumps({"segments": lengths, "total_chunks": len(chunk_ids), "results": results},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
