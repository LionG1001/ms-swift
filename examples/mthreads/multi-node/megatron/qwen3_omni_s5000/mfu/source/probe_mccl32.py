#!/usr/bin/env python3
"""32-rank MCCL smoke test across 4 nodes x 8 GPUs: init, allreduce, p2p ring.

torchrun --nnodes 4 --node_rank R --nproc_per_node 8 probe_mccl32.py
Reproduces the training container's crash at MCCL init with RoCE ("stack
smashing detected") in ~1 minute and lets MCCL env variants be tried quickly.
Reports per-rank init time, a 1 MiB bf16 allreduce, and a send/recv ring
between pipeline-neighbour ranks (r -> r+8) of a 32 MiB tensor.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    t0 = time.perf_counter()
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=240))
    t_init = time.perf_counter() - t0
    small = torch.ones(1 << 19, dtype=torch.bfloat16, device="musa") * (rank + 1)
    for _ in range(3):
        dist.all_reduce(small)
        torch.musa.synchronize()
    ok = bool(torch.all(small.float() == sum(range(1, world + 1))).item())
    big = torch.randn(8192, 2048, dtype=torch.bfloat16, device="musa")
    nxt, prv = (rank + 8) % world, (rank - 8) % world
    rtts = []
    for _ in range(5):
        dist.barrier(); torch.musa.synchronize()
        t1 = time.perf_counter()
        ops = []
        if rank < 8:
            ops.append(dist.isend(big, nxt)); ops.append(dist.irecv(big, nxt))
        else:
            ops.append(dist.irecv(big, prv)); ops.append(dist.isend(big, prv))
        for op in ops:
            op.wait()
        torch.musa.synchronize()
        rtts.append((time.perf_counter() - t1) * 1e3)
    res = {"rank": rank, "init_s": round(t_init, 1), "allreduce_ok": ok, "p2p_rtt_ms": round(statistics.median(rtts), 1),
           "hca": os.environ.get("MCCL_IB_HCA"), "gid": os.environ.get("MCCL_IB_GID_INDEX")}
    if rank in (0, 8, 16, 24):
        print("PROBE_RESULT " + json.dumps(res), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
