#!/usr/bin/env python3
"""Is MCCL_PROTOS=1 (LL128) correct on this MUSA MCCL build, and why is it fast?

MCCL_PROTOS=1 made a 32 MiB 4-rank All-Gather 8x faster than the Simple protocol
in probe_mccl4.py, faster than PCIe P2P can carry. Before trusting it in training
this probe checks, for several sizes: (1) bitwise-correct All-Gather against
independently seeded shards, (2) ReduceScatter against an fp32 reference,
(3) that the output really comes over the wire — rank r's shard is only
obtainable from rank r (seeded by rank, never shared), and (4) repeated runs
for stability. Also prints MCCL's own INFO lines for the transport used.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

SIZES = [((8192, 2048), torch.bfloat16), ((8192, 128), torch.float32), ((4096, 1000), torch.bfloat16), ((1 << 20, 1), torch.float32)]


def seeded(rank, shape, dtype):
    gen = torch.Generator(device="musa")
    gen.manual_seed(1000 + rank)
    return torch.randn(*shape, dtype=torch.float32, device="musa", generator=gen).to(dtype)


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=120))
    group = dist.new_group([0, 1, 2, 3])
    world = 4
    report = {"rank": rank, "protos": os.environ.get("MCCL_PROTOS"), "checks": []}
    for shape, dtype in SIZES:
        mine = seeded(rank, shape, dtype)
        expected = torch.cat([seeded(r, shape, dtype) for r in range(world)], dim=0)
        gathered = torch.empty_like(expected)
        times = []
        results = []
        for it in range(8):
            gathered.zero_()
            torch.musa.synchronize(); dist.barrier()
            t0 = time.perf_counter()
            dist.all_gather_into_tensor(gathered, mine, group=group)
            torch.musa.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
            results.append(bool(torch.equal(gathered, expected)))
        # reduce_scatter: sum over ranks of seeded full tensors; compare to fp32 reference
        full = seeded(rank, (world * shape[0], shape[1]), dtype)
        ref = sum(seeded(r, (world * shape[0], shape[1]), torch.float32) for r in range(world))
        out = torch.empty_like(mine)
        rs_times, rs_ok = [], []
        for it in range(4):
            out.zero_()
            torch.musa.synchronize(); dist.barrier()
            t0 = time.perf_counter()
            dist.reduce_scatter_tensor(out, full, group=group)
            torch.musa.synchronize()
            rs_times.append((time.perf_counter() - t0) * 1e3)
            rs_ok.append(bool(torch.allclose(out.float(), ref[rank * shape[0]:(rank + 1) * shape[0]], rtol=1e-2, atol=1e-2 if dtype == torch.bfloat16 else 1e-3)))
        nbytes = mine.numel() * mine.element_size()
        report["checks"].append({
            "shape": list(shape), "dtype": str(dtype).replace("torch.", ""), "MiB": round(nbytes / 2**20, 1),
            "ag_median_ms": round(statistics.median(times), 3), "ag_gbps": round(world * nbytes / statistics.median(times) / 1e6, 1),
            "ag_bitwise_ok_all_runs": all(results), "rs_median_ms": round(statistics.median(rs_times), 3), "rs_close_ok": all(rs_ok),
        })
    if rank == 0:
        print("PROBE_RESULT " + json.dumps(report), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
