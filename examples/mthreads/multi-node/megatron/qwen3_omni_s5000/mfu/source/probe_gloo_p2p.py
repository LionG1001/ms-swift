#!/usr/bin/env python3
"""gloo point-to-point throughput between two nodes with pinned host staging.

torchrun --nnodes 2 --nproc_per_node 1 probe_gloo_p2p.py (host network)
Mirrors qwen_gloo_p2p: device tensor -> pinned host -> gloo isend/irecv -> device.
Reports the round-trip time of a 32 MiB bf16 tensor for (a) gloo on CPU pinned
buffers and (b) the full device->host->gloo->host->device path.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist


def rtt(fn_send, fn_recv, rounds):
    out = []
    for _ in range(rounds):
        dist.barrier()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        if RANK == 0:
            fn_send()
            fn_recv()
        else:
            fn_recv()
            fn_send()
        torch.musa.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


RANK = int(os.environ["RANK"])
torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
dist.init_process_group(backend="gloo", timeout=timedelta(seconds=120))
peer = 1 - RANK
n = 8192 * 2048
dev = torch.randn(8192, 2048, dtype=torch.bfloat16, device="musa")
pin = torch.empty(8192, 2048, dtype=torch.bfloat16, pin_memory=True)
res = {"rank": RANK, "ifname": os.environ.get("GLOO_SOCKET_IFNAME"), "pin": bool(pin.is_pinned())}


def cpu_send():
    dist.isend(pin, peer).wait()


def cpu_recv():
    dist.irecv(pin, peer).wait()


def staged_send():
    pin.copy_(dev)
    dist.isend(pin, peer).wait()


def staged_recv():
    dist.irecv(pin, peer).wait()
    dev.copy_(pin)


for name, fs, fr in (("gloo_pinned_cpu", cpu_send, cpu_recv), ("gloo_staged_device", staged_send, staged_recv)):
    rtt(fs, fr, 2)
    t = rtt(fs, fr, 8)
    res[name] = {"rtt_median_ms": round(statistics.median(t), 1), "rtt_min_ms": round(min(t), 1), "rtt_max_ms": round(max(t), 1),
                 "one_way_MBps": round(32 / (statistics.median(t) / 2 * 1e-3))}
if RANK == 0:
    print("PROBE_RESULT " + json.dumps(res), flush=True)
dist.barrier()
dist.destroy_process_group()
