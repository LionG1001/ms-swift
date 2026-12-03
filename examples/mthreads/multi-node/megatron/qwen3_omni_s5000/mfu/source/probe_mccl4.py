#!/usr/bin/env python3
"""4-rank MCCL All-Gather / ReduceScatter latency for the EP4 token-dispatch shapes.

torchrun --nproc_per_node=4 probe_mccl4.py   (env knobs applied by the driver)

Mirrors the shapes the AllGather dispatcher issues per layer on the EP4 group:
All-Gather of a [8192, 2048] bf16 shard (32 MiB sent, 96 MiB received), the
matching bf16 ReduceScatter, and the small fp32 [8192, 128] routing-probability
All-Gather. Prints one PROBE_RESULT line with median per-call milliseconds.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

REPEAT = 30


def median_ms(fn):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    samples = []
    for _ in range(REPEAT):
        torch.musa.synchronize()
        dist.barrier()
        start = time.perf_counter()
        fn()
        torch.musa.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=120))
    group = dist.new_group([0, 1, 2, 3])
    hidden = torch.randn(8192, 2048, dtype=torch.bfloat16, device="musa")
    gathered = torch.empty(4 * 8192, 2048, dtype=torch.bfloat16, device="musa")
    full = torch.randn(4 * 8192, 2048, dtype=torch.bfloat16, device="musa")
    shard_out = torch.empty(8192, 2048, dtype=torch.bfloat16, device="musa")
    probs = torch.randn(8192, 128, dtype=torch.float32, device="musa")
    probs_out = torch.empty(4 * 8192, 128, dtype=torch.float32, device="musa")
    result = {
        "rank": rank,
        "algos": os.environ.get("MCCL_ALGOS"), "protos": os.environ.get("MCCL_PROTOS"),
        "max_nchannels": os.environ.get("MCCL_MAX_NCHANNELS"), "buffsize": os.environ.get("MCCL_BUFFSIZE"),
        "ag_hidden_32MiB_ms": round(median_ms(lambda: dist.all_gather_into_tensor(gathered, hidden, group=group)), 3),
        "rs_hidden_32MiB_ms": round(median_ms(lambda: dist.reduce_scatter_tensor(shard_out, full, group=group)), 3),
        "ag_probs_4MiB_ms": round(median_ms(lambda: dist.all_gather_into_tensor(probs_out, probs, group=group)), 3),
    }
    if rank == 0:
        print("PROBE_RESULT " + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
