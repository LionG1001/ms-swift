"""Split the parameter All-Gather into buckets while keeping gradient ReduceScatter synchronous.

Megatron's DistributedDataParallel.__init__ sets ddp_config.bucket_size to None when
overlap_grad_reduce is False, which puts every parameter of a buffer into a single
bucket. With overlap_param_gather=True the per-bucket prefetch (a module waiting on its
bucket's All-Gather also dispatches the next bucket's) then degenerates to one exposed
All-Gather for all expert parameters: 0.265 s on the 11/27 candidate trace
(EXPERT_DATA_PARALLEL_GROUP allgather_into_tensor_coalesced, 1 call).

This wrapper keeps bucket_size finite during __init__ by temporarily reporting
overlap_grad_reduce=True, then restores the caller's value. The bucket groups hold the
same config object and read overlap_grad_reduce at call time, so gradient ReduceScatter
stays synchronous and the 11/27 async-overlap abort is not re-entered.

bucket_size is in elements (Megatron convention). One decoder layer of this model holds
about 151M expert parameters per EP4 rank, so 160000000 is roughly one layer per bucket
and 40000000 is Megatron's default granularity. Set QWEN_DDP_BUCKET_SIZE to override.
"""

import os

from megatron.core.distributed import distributed_data_parallel as _ddp

_orig_init = _ddp.DistributedDataParallel.__init__
_installed = False


class _Stage0Proxy:
    """Stand-in for the pipeline group during DDP __init__: Megatron disables bucketing
    on every stage but the first (`if disable_bucketing or pp_rank > 0: bucket_size =
    None`, "data-parallel communication on these stages is not on the critical path").
    In our PP2 layout the last stage holds 30 layers and is the bottleneck, and its
    whole expert buffer (9 GB) is then gathered in one exposed All-Gather plus one
    ReduceScatter per step (0.9 s, the 'mccl other' bucket of the stage-1 trace).
    Reporting pp rank 0 during __init__ keeps the bucketing on every stage."""

    def __init__(self, group):
        self._g = group

    def rank(self):
        return 0

    def __getattr__(self, name):
        return getattr(self._g, name)


def _with_stage0_proxy(fn):
    """Run fn() with ProcessGroupCollection.setup_process_groups_for_ddp returning a
    proxied pp_group; the DDP instance's pp_group is restored to the real one after."""
    try:
        from megatron.core.process_groups_config import ProcessGroupCollection
    except Exception as exc:  # pragma: no cover - path moved
        print(f"QWEN_DDP_BUCKETS: cannot import ProcessGroupCollection ({exc!r}); stages > 0 stay unbucketed", flush=True)
        return fn
    original = ProcessGroupCollection.setup_process_groups_for_ddp

    def patched(*args, **kwargs):
        d = original(*args, **kwargs)
        g = d.get("pp_group")
        if g is not None and not isinstance(g, list):
            d["pp_group"] = _Stage0Proxy(g)
        return d

    ProcessGroupCollection.setup_process_groups_for_ddp = patched
    try:
        return fn()
    finally:
        ProcessGroupCollection.setup_process_groups_for_ddp = original


def _restore_real_pp_group(ddp):
    g = getattr(ddp, "pp_group", None)
    if isinstance(g, _Stage0Proxy):
        ddp.pp_group = g._g


def _init(self, *args, **kwargs):
    ddp_config = kwargs.get("ddp_config", args[1] if len(args) > 1 else None)
    forced = None
    if ddp_config is not None and ddp_config.overlap_param_gather and not ddp_config.overlap_grad_reduce:
        forced = int(os.environ.get("QWEN_DDP_BUCKET_SIZE", "160000000"))
        ddp_config.bucket_size = forced
        ddp_config.overlap_grad_reduce = True  # only for the duration of __init__
    try:
        if os.environ.get("QWEN_BUCKET_ALL_STAGES", "0") == "1":
            _with_stage0_proxy(lambda: _orig_init(self, *args, **kwargs))
            _restore_real_pp_group(self)
        else:
            _orig_init(self, *args, **kwargs)
    finally:
        if forced is not None:
            ddp_config.overlap_grad_reduce = False
            ddp_config.bucket_size = forced
    if forced is not None and int(os.environ.get("RANK", "0")) == 0:
        dense = len(getattr(self, "bucket_groups", []))
        expert = len(getattr(self, "expert_parallel_bucket_groups", []))
        print(
            f"QWEN_DDP_BUCKETS active: bucket_size={forced} dense_groups={dense} "
            f"expert_groups={expert} overlap_grad_reduce={ddp_config.overlap_grad_reduce}",
            flush=True,
        )
    if os.environ.get("QWEN_GLOO_DEBUG", "0") == "1":
        dense = len(getattr(self, "bucket_groups", []))
        expert = len(getattr(self, "expert_parallel_bucket_groups", []))
        sizes = sorted({b.param_data.numel() * b.param_data.element_size() for g in getattr(self, "expert_parallel_bucket_groups", []) for b in g.buckets})
        print(f"[gloo-p2p r{os.environ.get('RANK', '0')}] DDP init: forced={forced} bucket_size={ddp_config.bucket_size} "
              f"overlap_pg={ddp_config.overlap_param_gather} overlap_gr={ddp_config.overlap_grad_reduce} dense_groups={dense} "
              f"expert_groups={expert} expert_bucket_bytes={sizes[:3]}..{sizes[-1:]}", flush=True)


def install():
    global _installed
    if _installed:
        return
    _ddp.DistributedDataParallel.__init__ = _init
    _installed = True
