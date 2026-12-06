"""Cross-node MCCL p2p and the stock gloo backend: how slow are they now?

The custom TCP transport exists because MCCL's Socket transport moved 32 MB in 1.8-3.9 s when it
was first measured. That number drove every later design, but it was never re-measured, and
Megatron's --overlap_p2p_comm only works with a backend whose handles follow its own contract
(our TCP transport deadlocks with it, r197-r203). If MCCL or gloo is now fast enough across nodes,
the stock path + overlap becomes the simplest way to hide the 13 s/step of p2p wait.

Runs on 2 nodes x 1 GPU with torchrun --nnodes=2 --nproc_per_node=1. Measures a 32 MB send/recv
ping-pong between rank 0 and rank 1 (the pipeline activation size) with each backend.
"""
import os
import time

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
torch.musa.set_device(0)
dev = torch.device("musa", 0)
host = os.environ.get("MASTER_ADDR", "10.121.32.16")
port = int(os.environ.get("MASTER_PORT", "29561"))


def bench(name, make_group, nbytes, n=20):
    g = make_group()
    buf = torch.randn(nbytes // 2, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        _pingpong(buf, g, use_musa=True)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        _pingpong(buf, g, use_musa=True)
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / n
    if rank == 0:
        print(f"{name:26s}: ping-pong {dt * 1e3:7.2f} ms  -> one-way {dt / 2 * 1e3:6.2f} ms  "
              f"{nbytes / (dt / 2) / 1e9:6.2f} GB/s", flush=True)


def _pingpong(buf, g, use_musa=True):
    peer = 1 - rank
    if rank == 0:
        dist.send(buf, peer, group=g)
        dist.recv(buf, peer, group=g)
    else:
        dist.recv(buf, peer, group=g)
        dist.send(buf, peer, group=g)


dist.init_process_group(backend="gloo", rank=rank, world_size=2)
g_gloo = dist.new_group([0, 1], backend="gloo")
# gloo works on CPU tensors; the pipeline stages device->host->device, so time that path
cpu = torch.randn(32 * 1024 * 1024 // 2, dtype=torch.bfloat16)
for _ in range(3):
    if rank == 0:
        dist.send(cpu, 1, group=g_gloo); dist.recv(cpu, 1, group=g_gloo)
    else:
        dist.recv(cpu, 0, group=g_gloo); dist.send(cpu, 0, group=g_gloo)
t0 = time.perf_counter()
N = 10
for _ in range(N):
    if rank == 0:
        dist.send(cpu, 1, group=g_gloo); dist.recv(cpu, 1, group=g_gloo)
    else:
        dist.recv(cpu, 0, group=g_gloo); dist.send(cpu, 0, group=g_gloo)
dt = (time.perf_counter() - t0) / N
if rank == 0:
    print(f"gloo (cpu tensor) 32 MB    : ping-pong {dt * 1e3:7.1f} ms  one-way {dt / 2 * 1e3:6.1f} ms  "
          f"{32e6 / (dt / 2) / 1e9:5.2f} GB/s", flush=True)
dist.destroy_process_group()
