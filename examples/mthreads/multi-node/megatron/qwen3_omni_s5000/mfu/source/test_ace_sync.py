#!/usr/bin/env python3
"""Unit check for qwen_ace_sync on a real two-rank MCCL group with fake buckets.

torchrun --nproc_per_node=2 test_ace_sync.py  (PYTHONPATH includes deps/)
Compares the copy-engine all-gather / reduce-scatter against torch.distributed.
"""

import os
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist
import megatron.core.distributed.distributed_data_parallel  # noqa: F401  (torch.cuda -> MUSA swap)
from megatron.core.distributed import param_and_grad_buffer as pgb

import qwen_ace_sync


class Bucket:
    def __init__(self, n):
        self.param_data = torch.zeros(2 * n, dtype=torch.bfloat16, device="musa")
        self.grad_data = torch.zeros(2 * n, dtype=torch.bfloat16, device="musa")
        self.gradient_scaling_factor = 1.0


class Group:
    def __init__(self, group, n):
        self.buckets = [Bucket(n)]
        self.intra_distributed_optimizer_instance_group = group
        self.intra_distributed_optimizer_instance_size = 2
        self.intra_distributed_optimizer_instance_rank = dist.get_rank(group)
        self.ddp_config = SimpleNamespace(overlap_param_gather=True, overlap_grad_reduce=False)
        self.is_first_batch = False
        self.previous_grad_reduce_bucket_group = None
        self.grad_reduce_handle = None
        self.param_gather_handle = None
        self.param_gather_dispatched = False


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=180))
    group = dist.new_group([0, 1])
    os.environ["QWEN_ACE_GRAD"] = "1"  # exercise the reduce-scatter path too
    qwen_ace_sync.install()
    n = 1_000_000
    g = Group(group, n)
    g.ddp_config.overlap_grad_reduce = True
    for size in (n, n // 3):  # full-size window first, then a smaller bucket
        g.buckets = [Bucket(size)]
        n_ = size
        # param all-gather: shard r holds r*1000 + arange
        g.buckets[0].param_data[rank * n_:(rank + 1) * n_] = (rank * 1000 + torch.arange(n_, device="musa", dtype=torch.float32)).bfloat16()
        qwen_ace_sync.pgb_start_param = None
        pgb._ParamAndGradBucketGroup.start_param_sync(g)
        g.param_gather_handle.wait()
        torch.musa.synchronize()
        full = g.buckets[0].param_data
        exp0 = (torch.arange(n_, device="musa", dtype=torch.float32)).bfloat16()
        exp1 = (1000 + torch.arange(n_, device="musa", dtype=torch.float32)).bfloat16()
        ag_ok = torch.equal(full[:n_], exp0) and torch.equal(full[n_:], exp1)
        # reference via torch.distributed
        ref = torch.empty_like(full)
        dist.all_gather_into_tensor(ref, full[rank * n_:(rank + 1) * n_], group=group)
        torch.musa.synchronize()
        ag_ref_ok = torch.equal(ref, full)
        # grad reduce-scatter: grad r = r*10000 + arange(full); compare with torch.distributed
        grad = g.buckets[0].grad_data
        grad.copy_((rank * 10000 + torch.arange(2 * n_, device="musa", dtype=torch.float32)).bfloat16())
        grad_ref = grad.clone()
        g.grad_reduce_handle = None
        pgb._ParamAndGradBucketGroup.start_grad_sync(g)
        if g.grad_reduce_handle is not None:
            g.grad_reduce_handle.wait()
        torch.musa.synchronize()
        ref_out = torch.empty(n_, dtype=torch.bfloat16, device="musa")
        dist.reduce_scatter_tensor(ref_out, grad_ref, group=group)
        torch.musa.synchronize()
        mine = grad[rank * n_:(rank + 1) * n_].float()
        rs_ok = torch.allclose(mine, ref_out.float(), rtol=1e-2, atol=0)
        rs_bitwise = torch.equal(grad[rank * n_:(rank + 1) * n_], ref_out)
        print(f"TEST rank={rank} n={n_} allgather_ok={ag_ok} matches_torch={ag_ref_ok} reduce_scatter_ok={bool(rs_ok)} reduce_scatter_bitwise={rs_bitwise} maxdiff={(mine - ref_out.float()).abs().max().item():.1f}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
