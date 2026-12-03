#!/usr/bin/env python3
"""Pipeline p2p latency between two nodes: Socket vs RoCE, global group vs pair group.

torchrun --nnodes 2 --node_rank R --nproc_per_node 1 probe_p2p.py
Rank 0 and rank 1 exchange a 32 MiB bf16 tensor (one pipeline micro-batch of
[8192, 2048]) 10 times each way on (a) the default group and (b) a 2-rank
subgroup, reporting per-round-trip milliseconds. The training run showed
Megatron's pipeline Send/Recv on the 32-rank global communicator taking ~3 s
per call over Socket; this isolates transport and group size.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist


def round_trip(group, tensor, rank, peer, rounds):
    times = []
    for _ in range(rounds):
        dist.barrier(group=group)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        if rank == 0:
            dist.send(tensor, peer, group=group)
            dist.recv(tensor, peer, group=group)
        else:
            dist.recv(tensor, peer, group=group)
            dist.send(tensor, peer, group=group)
        torch.musa.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=300))
    peer = 1 - rank
    tensor = torch.randn(8192, 2048, dtype=torch.bfloat16, device="musa")
    pair = dist.new_group([0, 1])
    dist.barrier()
    result = {"rank": rank, "ib_hca": os.environ.get("MCCL_IB_HCA"), "ib_disable": os.environ.get("MCCL_IB_DISABLE")}
    for name, group in (("global_group", dist.group.WORLD), ("pair_group", pair)):
        try:
            warm = round_trip(group, tensor, rank, peer, 2)
            times = round_trip(group, tensor, rank, peer, 8)
            result[name] = {"rtt_median_ms": round(statistics.median(times), 1), "rtt_min_ms": round(min(times), 1), "rtt_max_ms": round(max(times), 1)}
        except Exception as exc:  # record, do not abort the other case
            result[name] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    if rank == 0:
        print("PROBE_RESULT " + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
