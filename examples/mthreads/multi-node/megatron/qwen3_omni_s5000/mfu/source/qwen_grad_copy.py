"""With one micro-batch per step, write each gradient into main_grad with copy_.

Megatron's DDP backward post-hook does param.main_grad.add_(param.grad.data) for
every parameter on every micro-batch, because main_grad accumulates across
micro-batches. zero_grad_buffer() clears main_grad at the start of each step, so
with gradient accumulation of exactly one micro-batch the first contribution is
the only one and add_ on zeros is a copy_: copy_ reads one tensor instead of two.
On the aceparamgrad2 trace the bf16 AddOp kernels total 0.17 s per step, roughly
half of them from this hook.

The rest of the hook (graph-capture guard, overlap assertion, grad_added_to_main_grad,
register_grad_ready) is reproduced from megatron.core.distributed.distributed_data_parallel.
Enable with QWEN_GRAD_COPY=1; only valid when gradient_accumulation_steps == 1.
"""

import os

from megatron.core.distributed import distributed_data_parallel as _ddp
from megatron.core.transformer.cuda_graphs import is_graph_capturing


def _make_backward_post_hook(self, param):
    def hook(*unused):
        if is_graph_capturing():
            return
        if param in self.param_to_bucket_group:
            assert param.requires_grad
            cudagraph_wgrad_ready_event = getattr(param, "_cudagraph_wgrad_ready_event", None)
            if self.ddp_config.overlap_grad_reduce and cudagraph_wgrad_ready_event is None:
                if not getattr(param, "is_gtp_weight_remat", False):
                    assert param.grad is not None, "param.grad being None is not safe when overlap_grad_reduce is True"
            if param.grad is not None and (
                not param.grad_added_to_main_grad or getattr(param, "zero_out_wgrad", False)
            ):
                # main_grad was zeroed for this step and one micro-batch means one contribution.
                param.main_grad.copy_(param.grad.data)
            param.grad = None
            if self.ddp_config.overlap_grad_reduce:
                self.param_to_bucket_group[param].register_grad_ready(param, self.force_all_reduce)

    return hook


def install():
    if os.environ.get("QWEN_GRAD_COPY", "0") != "1":
        return
    if getattr(_ddp.DistributedDataParallel, "_grad_copy_patched", False):
        return
    _ddp.DistributedDataParallel._make_backward_post_hook = _make_backward_post_hook
    _ddp.DistributedDataParallel._grad_copy_patched = True
    if int(os.environ.get("RANK", "0")) == 0:
        print("QWEN_GRAD_COPY active: main_grad.copy_(grad) in the DDP backward hook (single micro-batch)", flush=True)
