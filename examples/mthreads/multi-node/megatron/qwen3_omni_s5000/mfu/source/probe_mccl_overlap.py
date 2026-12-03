#!/usr/bin/env python3
"""Does an async MCCL all-gather overlap with compute on this torch_musa stack?

torchrun --nproc_per_node=2 probe_mccl_overlap.py

Mirrors Megatron's overlap_param_gather pattern on a 2-rank group (the expert
data-parallel group of the EP4 run): each rank holds an 80M-element bf16 shard
and all-gathers 160 MB from its peer, while a bf16 matmul loop of comparable
length runs on the compute stream. Four timings are reported after warm-up:

  compute   matmul loop alone
  ag        synchronous all-gather alone
  seq       synchronous all-gather, then the matmul loop
  overlap   all-gather(async_op=True) -> matmul loop -> handle.wait()

If overlap ~= max(compute, ag) the collective runs on its own stream; if it
resembles compute + ag the collective is serialized with compute, and Megatron's
bucket prefetch cannot hide parameter all-gathers on this stack. A short
profiler trace of the overlap case is parsed to report the stream ids and
whether the MCCL kernel's interval intersects the matmul kernels' intervals.
"""

import json
import os
import sys
import time

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

SHARD = 80_000_000  # bf16 elements per rank -> 160 MB received from the peer
MATMUL = 8192
ITERS = 16  # ~2.4 ms per 8192^3 bf16 matmul at the S5000's peak -> ~40-80 ms
WARMUP = 3
REPEAT = 5


def compute_loop(a, b, iters):
    out = a
    for _ in range(iters):
        out = torch.mm(out, b)
    return out


def timed(fn, sync_before=True):
    if sync_before:
        torch.musa.synchronize()
    start = time.perf_counter()
    fn()
    torch.musa.synchronize()
    return time.perf_counter() - start


def median(values):
    values = sorted(values)
    return values[len(values) // 2]


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", timeout=__import__("datetime").timedelta(seconds=120))
    group = dist.new_group([0, 1])
    shard = torch.randn(SHARD // 4096, 4096, dtype=torch.bfloat16, device="musa")
    gathered = torch.empty(2 * SHARD // 4096, 4096, dtype=torch.bfloat16, device="musa")
    a = torch.randn(MATMUL, MATMUL, dtype=torch.bfloat16, device="musa")
    b = torch.randn(MATMUL, MATMUL, dtype=torch.bfloat16, device="musa") * 0.02

    def ag_sync():
        dist.all_gather_into_tensor(gathered, shard, group=group)

    def ag_async():
        return dist.all_gather_into_tensor(gathered, shard, group=group, async_op=True)

    def overlap():
        handle = ag_async()
        compute_loop(a, b, ITERS)
        handle.wait()

    def overlap_rev():
        # Compute enqueued first, then the all-gather: separates "dispatch blocks the
        # CPU" from "collective shares the compute stream" as the reason for no overlap.
        compute_loop(a, b, ITERS)
        handle = ag_async()
        handle.wait()

    side = torch.musa.Stream()

    def overlap_side():
        # Same all-gather, but issued on a dedicated stream with explicit events in
        # both directions. If this overlaps, torch_musa is enqueuing collectives on the
        # caller's stream and Megatron's sync could be patched to use a side stream.
        ready = torch.musa.Event()
        ready.record()
        with torch.musa.stream(side):
            side.wait_event(ready)
            handle = dist.all_gather_into_tensor(gathered, shard, group=group, async_op=True)
            done = torch.musa.Event()
            done.record(side)
        compute_loop(a, b, ITERS)
        torch.musa.current_stream().wait_event(done)
        handle.wait()

    def seq():
        ag_sync()
        compute_loop(a, b, ITERS)

    def compute():
        compute_loop(a, b, ITERS)

    for _ in range(WARMUP):
        compute(); ag_sync(); overlap(); overlap_rev(); overlap_side()
    result = {
        "rank": rank,
        "shard_elements": SHARD,
        "recv_MB": SHARD * 2 / 1e6,
        "avoid_record_streams": os.environ.get("TORCH_MCCL_AVOID_RECORD_STREAMS"),
        "compute_ms": median([timed(compute) for _ in range(REPEAT)]) * 1e3,
        "ag_ms": median([timed(ag_sync) for _ in range(REPEAT)]) * 1e3,
        "seq_ms": median([timed(seq) for _ in range(REPEAT)]) * 1e3,
        "overlap_ms": median([timed(overlap) for _ in range(REPEAT)]) * 1e3,
        "overlap_rev_ms": median([timed(overlap_rev) for _ in range(REPEAT)]) * 1e3,
        "overlap_side_ms": median([timed(overlap_side) for _ in range(REPEAT)]) * 1e3,
    }
    result["overlap_minus_max_ms"] = result["overlap_ms"] - max(result["compute_ms"], result["ag_ms"])
    result["overlap_rev_minus_max_ms"] = result["overlap_rev_ms"] - max(result["compute_ms"], result["ag_ms"])
    result["overlap_side_minus_max_ms"] = result["overlap_side_ms"] - max(result["compute_ms"], result["ag_ms"])
    result["overlap_minus_sum_ms"] = result["overlap_ms"] - (result["compute_ms"] + result["ag_ms"])

    # Profiler: stream ids of the MCCL kernel vs matmul kernels in the overlap case.
    # Off by default: the MUSA profiler capture hung rank 0 in the first run.
    if rank == 0 and os.environ.get("PROBE_TRACE", "0") == "1":
        dist.barrier()  # make sure the peer has finished its timing loops first
        from torch.profiler import ProfilerActivity, profile
        activities = [ProfilerActivity.CPU]
        if hasattr(ProfilerActivity, "MUSA"):
            activities.append(ProfilerActivity.MUSA)
        elif hasattr(ProfilerActivity, "CUDA"):
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities) as prof:
            overlap()
            torch.musa.synchronize()
        path = f"/tmp/probe_mccl_overlap_rank{rank}.json"
        prof.export_chrome_trace(path)
        events = [e for e in json.load(open(path))["traceEvents"]
                  if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset", "Kernel", "gpu_kernel")]
        mccl = [e for e in events if "mccl" in e["name"].lower()]
        mm = [e for e in events if "gemm" in e["name"].lower() or "matmul" in e["name"].lower()]
        def span(evs):
            return (min(e["ts"] for e in evs), max(e["ts"] + e["dur"] for e in evs)) if evs else None
        mccl_span, mm_span = span(mccl), span(mm)
        intersect = None
        if mccl_span and mm_span:
            lo, hi = max(mccl_span[0], mm_span[0]), min(mccl_span[1], mm_span[1])
            intersect = max(0.0, hi - lo) / 1e3
        result["trace"] = {
            "mccl_kernels": len(mccl), "mccl_streams": sorted({e.get("tid") for e in mccl}),
            "mccl_span_ms": [round(x / 1e3, 2) for x in mccl_span] if mccl_span else None,
            "matmul_kernels": len(mm), "matmul_streams": sorted({e.get("tid") for e in mm}),
            "matmul_span_ms": [round(x / 1e3, 2) for x in mm_span] if mm_span else None,
            "intersect_ms": round(intersect, 2) if intersect is not None else None,
            "top_events": sorted(((round(e["dur"] / 1e3, 2), e.get("tid"), e["name"][:60]) for e in events), reverse=True)[:6],
        }
        dist.barrier()  # rank 1 waits here (after its own print) while rank 0 traces
    print("PROBE_RESULT " + json.dumps(result), flush=True)
    if rank != 0:
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
