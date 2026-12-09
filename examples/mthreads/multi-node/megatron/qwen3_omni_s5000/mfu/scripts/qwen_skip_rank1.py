"""Skip parameter/gradient sync for one-rank optimizer instance groups.

With PP across nodes the expert data-parallel group has one rank per stage, yet
Megatron's distributed optimizer still issues an All-Gather and a ReduceScatter
on it: the MCCL log of the 4-node PP run shows 16 x 1.5 GB AllGathers and 8 x
1.5 GB ReduceScatters per step on a nranks=1 communicator (pure self-copies,
~36 GB of traffic per step). On a one-rank group the gathered parameters are
already in place and the ReduceScatter output is the shard view, so both calls
are identities; this patch marks them dispatched/finished without the copies.
"""

import os

_installed = False


def install():
    global _installed
    if _installed or os.environ.get("QWEN_SKIP_RANK1_SYNC", "0") != "1":
        return
    from megatron.core.distributed import param_and_grad_buffer as pgb

    orig_param = pgb._ParamAndGradBucketGroup.start_param_sync
    orig_grad = pgb._ParamAndGradBucketGroup.start_grad_sync

    def start_param_sync(self, force_sync=False):
        if getattr(self, "intra_distributed_optimizer_instance_size", 2) == 1:
            self.param_gather_handle = None
            self.param_gather_dispatched = True
            return
        return orig_param(self, force_sync)

    def start_grad_sync(self, force_all_reduce=False):
        if getattr(self, "intra_distributed_optimizer_instance_size", 2) == 1:
            self.grad_reduce_handle = None
            return orig_grad(self, force_all_reduce) if force_all_reduce else None
        return orig_grad(self, force_all_reduce)

    pgb._ParamAndGradBucketGroup.start_param_sync = start_param_sync
    pgb._ParamAndGradBucketGroup.start_grad_sync = start_grad_sync
    _installed = True
    if int(os.environ.get("RANK", "0")) == 0:
        print("QWEN_SKIP_RANK1_SYNC active: no self-copy collectives on 1-rank optimizer groups", flush=True)
