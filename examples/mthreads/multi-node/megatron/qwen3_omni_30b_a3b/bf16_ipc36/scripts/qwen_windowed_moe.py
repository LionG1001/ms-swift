"""Checkpoint MoE activations on selected microbatches of a non-interleaved pipeline."""

import os
import torch
from contextvars import ContextVar, copy_context
from functools import wraps
from torch.utils.checkpoint import checkpoint


# Set by qwen_optimizer_state_paging.install before the first microbatch.
_pager43 = None


def install():
    selected_per_window = int(os.environ.get('QWEN_MOE_RECOMPUTE_WINDOW', '0'))
    head_layers = os.environ.get('QWEN_HEAD_EXPERT_RECOMPUTE_LAYERS', '')
    head_limit = int(head_layers) if head_layers else None
    tail_layers = int(os.environ.get('QWEN_TAIL_EXPERT_RECOMPUTE_LAYERS', '0'))
    if selected_per_window <= 0 and tail_layers <= 0:
        return

    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel import schedules
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer

    if getattr(schedules.forward_step, '_qwen_windowed_moe', False):
        return

    scheduled = ContextVar('qwen_checkpoint_this_microbatch', default=(None, False, None))
    local_experts = ContextVar('qwen_checkpoint_local_experts', default=None)
    mb43 = ContextVar('mb43', default=None)
    original_step = schedules.forward_step
    original_moe = MoELayer.forward
    original_experts = TEGroupedMLP.forward
    reported = set()

    @wraps(original_step)
    def forward_step(*args, **kwargs):
        index = kwargs.get('current_microbatch')
        active = None
        tail = False
        local_limit = None
        if index is not None and parallel_state.get_virtual_pipeline_model_parallel_world_size() is None:
            stages = parallel_state.get_pipeline_model_parallel_world_size()
            stage = parallel_state.get_pipeline_model_parallel_rank()
            window = stages - stage
            active = window > 1 and index % window < selected_per_window
            tail = stages > 1 and window == 1 and tail_layers > 0
            local_limit = head_limit if stage == 0 else None
        mtok = mb43.set(index)
        token = scheduled.set((active, tail, local_limit))
        try:
            return original_step(*args, **kwargs)
        finally:
            mb43.reset(mtok)
            scheduled.reset(token)

    @wraps(original_moe)
    def moe_forward(self, *args, **kwargs):
        active, tail, local_limit = scheduled.get()
        if active is None or not self.training or not torch.is_grad_enabled():
            return original_moe(self, *args, **kwargs)
        if mb43.get() == 0 and self.layer_number in (8, 32):
            _pager43.release43()
        if mb43.get() == 31 and self.layer_number == 10:
            x = args[0] if args else kwargs['hidden_states']
            assert x.requires_grad
            x.register_hook(_pager43.prefetch43)
        if 19 <= self.layer_number <= 48:
            if 'retained' not in reported:
                print(
                    f'RETAIN36 rank={os.environ["RANK"]} first={self.layer_number} previous={self.experts.activation_recompute}',
                    flush=True,
                )
                reported.add('retained')
            self.experts.activation_recompute = False
        if self.moe_layer_recompute and selected_per_window > 0:
            self.moe_layer_recompute = active
            try:
                return original_moe(self, *args, **kwargs)
            finally:
                self.moe_layer_recompute = True
        tail_checkpoint = tail and self.config.num_layers - tail_layers < self.layer_number <= self.config.num_layers
        window_checkpoint = active and local_limit is None
        if self.moe_layer_recompute or not (window_checkpoint or tail_checkpoint):
            return original_moe(self, *args, **kwargs)
        token = local_experts.set(self.experts)
        try:
            return original_moe(self, *args, **kwargs)
        finally:
            local_experts.reset(token)

    @wraps(original_experts)
    def experts_forward(self, *args, **kwargs):
        if (
            self is not local_experts.get()
            or not self.activation_recompute
            or kwargs.get('output_buffer') is not None
            or kwargs.get('grad_input_buffer') is not None
        ):
            return original_experts(self, *args, **kwargs)
        if 'local' not in reported:
            print(f'QWEN_MOE_RECOMPUTE_WINDOW rank={os.environ.get("RANK", "?")} local_experts active', flush=True)
            reported.add('local')
        expert_context = copy_context()

        def forward_without_nested_checkpoint(*inputs, **options):
            previous = self.activation_recompute
            self.activation_recompute = False
            try:
                return expert_context.copy().run(original_experts, self, *inputs, **options)
            finally:
                self.activation_recompute = previous

        return checkpoint(forward_without_nested_checkpoint, *args, use_reentrant=False, **kwargs)

    forward_step._qwen_windowed_moe = True
    schedules.forward_step = forward_step
    MoELayer.forward = moe_forward
    TEGroupedMLP.forward = experts_forward
