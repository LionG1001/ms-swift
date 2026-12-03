#!/usr/bin/env python3
"""Intra-node EP4 All-Gather / ReduceScatter bandwidth inside a multi-node job.

torchrun --nnodes N --node_rank R --nproc_per_node 8 probe_ep_ag.py
Each group of 4 consecutive ranks (an EP4 group) does an All-Gather of a
32 MiB bf16 shard (hidden states of one sequence) and a ReduceScatter of the
gathered 128 MiB tensor, 20 times, reporting the median. Compare with the
single-node reference (74 GB/s for the 96 MiB All-Gather, ~147 GB/s RS fp32).
"""

import json
import os
import statistics

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist
from datetime import timedelta

rank = int(os.environ["RANK"])
torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
dist.init_process_group(backend="mccl", timeout=timedelta(seconds=180))
ep = dist.new_group(list(range((rank // 4) * 4, (rank // 4) * 4 + 4)))
shard = torch.randn(8192, 2048, dtype=torch.bfloat16, device="musa")
full = torch.empty(4 * 8192, 2048, dtype=torch.bfloat16, device="musa")
full_bf = torch.randn(4 * 8192, 2048, dtype=torch.bfloat16, device="musa")
out_bf = torch.empty(8192, 2048, dtype=torch.bfloat16, device="musa")
full_f32 = full_bf.float()
out_f32 = torch.empty(8192, 2048, dtype=torch.float32, device="musa")


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.musa.synchronize(); dist.barrier(group=ep); torch.musa.synchronize()
    ts = []
    for _ in range(n):
        t0 = torch.musa.Event(enable_timing=True); t1 = torch.musa.Event(enable_timing=True)
        t0.record(); fn(); t1.record(); torch.musa.synchronize()
        ts.append(t0.elapsed_time(t1))
    return statistics.median(ts)


res = {"rank": rank, "world": int(os.environ["WORLD_SIZE"])}
res["allgather_4x32MiB_ms"] = round(bench(lambda: dist.all_gather_into_tensor(full, shard, group=ep)), 2)
res["rs_bf16_128MiB_ms"] = round(bench(lambda: dist.reduce_scatter_tensor(out_bf, full_bf, group=ep)), 2)
res["rs_fp32_256MiB_ms"] = round(bench(lambda: dist.reduce_scatter_tensor(out_f32, full_f32, group=ep)), 2)
if rank % 4 == 0:
    print("PROBE_RESULT " + json.dumps(res), flush=True)
dist.barrier()
dist.destroy_process_group()
