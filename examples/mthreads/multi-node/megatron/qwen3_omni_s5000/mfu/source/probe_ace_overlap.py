#!/usr/bin/env python3
"""Does an ACE (copy-engine) MCCL exchange overlap with persistent GEMMs here?

torchrun --nproc_per_node=2 probe_ace_overlap.py   (PYTHONPATH must include deps/)

Same 2-rank, 160 MB exchange as probe_mccl_overlap.py, but moved on the
asynchronous copy engine through ace_alltoall.all_to_all (symmetric window +
mcclAllToAllv), which is what an all-gather on a 2-rank group reduces to with
fixed counts. Reports compute / exchange / sequential / overlapped medians.
"""

import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

# ace_alltoall.py relies on the torch.cuda -> MUSA swap that importing Megatron's
# DDP module performs; this probe does not build a model, so import it directly.
import megatron.core.distributed.distributed_data_parallel  # noqa: F401,E402
from ace_alltoall import all_to_all, wait_tensor  # noqa: E402

SHARD = 80_000_000
MATMUL = 8192
ITERS = 16
REPEAT = 5


def compute_loop(a, b, iters):
    out = a
    for _ in range(iters):
        out = torch.mm(out, b)
    return out


def timed(fn):
    torch.musa.synchronize()
    start = time.perf_counter()
    fn()
    torch.musa.synchronize()
    return time.perf_counter() - start


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=180))
    group = dist.new_group([0, 1])
    n = SHARD
    shard = torch.randn(n, dtype=torch.bfloat16, device="musa")
    # mcclAllToAllv partitions the send buffer per destination; an all-gather sends
    # the local shard to every rank, so the send buffer carries it once per peer.
    send_buf = shard.repeat(2)
    a = torch.randn(MATMUL, MATMUL, dtype=torch.bfloat16, device="musa")
    b = torch.randn(MATMUL, MATMUL, dtype=torch.bfloat16, device="musa") * 0.02

    def ace_exchange():
        out = all_to_all(send_buf, group, [n, n], [n, n])
        wait_tensor(out)
        return out

    def compute():
        compute_loop(a, b, ITERS)

    def seq():
        ace_exchange()
        compute()

    def overlap():
        out = all_to_all(send_buf, group, [n, n], [n, n])
        compute()
        wait_tensor(out)

    def overlap_rev():
        compute()
        out = all_to_all(send_buf, group, [n, n], [n, n])
        wait_tensor(out)

    for _ in range(3):
        compute(); ace_exchange(); overlap(); overlap_rev()
    out = ace_exchange()
    dist.barrier()
    result = {
        "rank": rank,
        "send_MB": n * 2 / 1e6,
        "recv_MB": out.numel() * 2 / 1e6,
        "output_ok": bool(torch.isfinite(out.float().sum()).item()),
        "compute_ms": statistics.median([timed(compute) for _ in range(REPEAT)]) * 1e3,
        "ace_ms": statistics.median([timed(ace_exchange) for _ in range(REPEAT)]) * 1e3,
        "seq_ms": statistics.median([timed(seq) for _ in range(REPEAT)]) * 1e3,
        "overlap_ms": statistics.median([timed(overlap) for _ in range(REPEAT)]) * 1e3,
        "overlap_rev_ms": statistics.median([timed(overlap_rev) for _ in range(REPEAT)]) * 1e3,
    }
    result["overlap_minus_max_ms"] = result["overlap_ms"] - max(result["compute_ms"], result["ace_ms"])
    result["overlap_rev_minus_max_ms"] = result["overlap_rev_ms"] - max(result["compute_ms"], result["ace_ms"])
    print("PROBE_RESULT " + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
