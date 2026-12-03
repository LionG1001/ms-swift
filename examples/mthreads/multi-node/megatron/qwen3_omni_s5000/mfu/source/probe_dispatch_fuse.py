#!/usr/bin/env python3
"""4-rank check of the map+probs fused gather against two separate gathers.

torchrun --nproc_per_node=4 probe_dispatch_fuse.py
Bitwise forward equality for both halves and for the gathered hidden; the
probs gradient from the fused path equals the separate path's (ReduceScatter of
the same grads); the map half receives no gradient. Also times both forms.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist
import megatron.core.distributed.distributed_data_parallel  # noqa: F401  (torch.cuda -> MUSA swap)
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

T, E, K, H = 8192, 128, 8, 2048


def timed(fn, n=20):
    for _ in range(3):
        fn()
    torch.musa.synchronize(); dist.barrier()
    s = []
    for _ in range(n):
        torch.musa.synchronize(); dist.barrier(); t0 = time.perf_counter()
        fn(); torch.musa.synchronize(); s.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(s)


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=120))
    g = dist.new_group([0, 1, 2, 3])
    gen = torch.Generator(device="musa"); gen.manual_seed(7 + rank)
    routing_map = torch.rand(T, E, device="musa", generator=gen) < (K / E)
    probs = (torch.rand(T, K, device="musa", generator=gen) * 0.1).requires_grad_(True)
    hidden = torch.randn(T, H, dtype=torch.bfloat16, device="musa", generator=gen)

    def separate():
        m = gather_from_sequence_parallel_region(routing_map, group=g)
        p = gather_from_sequence_parallel_region(probs, group=g)
        h = gather_from_sequence_parallel_region(hidden, group=g)
        return m, p, h

    def fused():
        packed = torch.cat([routing_map.to(probs.dtype), probs], dim=1)
        gathered = gather_from_sequence_parallel_region(packed, group=g)
        h = gather_from_sequence_parallel_region(hidden, group=g)
        return gathered[:, :E].bool(), gathered[:, E:], h

    m0, p0, h0 = separate(); (p0 * 2).sum().backward()
    grad_sep = probs.grad.clone(); probs.grad = None
    m1, p1, h1 = fused(); (p1 * 2).sum().backward()
    grad_fused = probs.grad.clone(); probs.grad = None
    torch.musa.synchronize()
    res = {
        "rank": rank,
        "map_equal": torch.equal(m0, m1), "probs_equal": torch.equal(p0, p1), "hidden_equal": torch.equal(h0, h1),
        "probs_grad_bitwise": torch.equal(grad_sep, grad_fused),
        "separate_ms": round(timed(separate), 3), "fused_ms": round(timed(fused), 3),
    }
    if rank == 0:
        print("PROBE_RESULT " + json.dumps(res), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
