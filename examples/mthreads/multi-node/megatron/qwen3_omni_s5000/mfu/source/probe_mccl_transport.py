"""Node-internal collective bandwidth vs the hardware link, per MCCL transport setting.

Opened coordinate: the transport backend. The 4-rank EP AllGather runs at p50 1165 us for 8 MB
(105 us best case, 208 us when synchronised). I never checked which link MCCL uses between the
8 cards of a node or whether a different MCCL transport setting changes it. This measures the
synchronised all-gather and all-reduce of the EP-sized messages (8 MB / 32 MB) on 4 GPUs under
each MCCL transport override the build documents, and reads the topology MCCL reports.

Runs inside the training image on 4 GPUs:
  torchrun --nproc_per_node=4 probe_mccl_transport.py
"""
import os
import socket
import time

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.musa.set_device(rank)
dev = torch.device("musa", rank)
dist.init_process_group(backend="mccl", rank=rank, world_size=world,
                        init_method="env://")
g = dist.new_group(list(range(world)))


def bench(name, fn, nbytes, n=30):
    x = torch.randn(nbytes // 2, device=dev, dtype=torch.bfloat16)
    out = torch.empty(x.numel() * world, device=dev, dtype=torch.bfloat16)   # all_gather output
    out1 = torch.empty_like(x)                                              # all_reduce output
    call = (lambda: fn(x, out)) if fn is all_gather else (lambda: fn(x, out1))
    for _ in range(5):
        call()
    torch.musa.synchronize()
    dist.barrier(group=g)
    ts = []
    for _ in range(n):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); call(); e1.record(); torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    if rank == 0:
        p50 = ts[len(ts) // 2]
        print(f"{name:34s} {nbytes/1e6:5.0f} MB  p50 {p50*1e3:8.0f} us  min {ts[0]*1e3:7.0f} us  "
              f"bus {nbytes*(world-1)/world/(p50/1e3)/1e9:6.1f} GB/s", flush=True)


def all_gather(x, out):
    dist.all_gather_into_tensor(out, x, group=g)


def all_reduce(x, out):
    out.copy_(x)
    dist.all_reduce(out, group=g)


if rank == 0:
    print("MCCL transport overrides in env:", {k: v for k, v in os.environ.items() if "MCCL" in k}, flush=True)
bench("all_gather 4 ranks", all_gather, 8 * 1024 * 1024)
bench("all_gather 4 ranks", all_gather, 32 * 1024 * 1024)
bench("all_reduce 4 ranks", all_reduce, 32 * 1024 * 1024)
bench("all_reduce 4 ranks", all_reduce, 128 * 1024 * 1024)
dist.destroy_process_group()
