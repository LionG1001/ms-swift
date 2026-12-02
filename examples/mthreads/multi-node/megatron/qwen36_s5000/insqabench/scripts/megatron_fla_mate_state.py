"""Reuse MATE's packed GDN recurrence state inside a checkpoint replay."""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps

import torch

from mate_train_state_source import training_state_variant


class _OriginalSavedTensors:
    def __init__(self, ctx, saved):
        self.ctx = ctx
        self.saved_tensors = saved

    def __getattr__(self, name):
        return getattr(self.ctx, name)


def enable_mate_training_state(gdn, original_prefill, counts):
    from fla.ops.common.chunk_delta_h import prepare_chunk_offsets

    backward_task_id = torch._C._current_graph_task_id
    lifetime = ExitStack()
    special_prefill = lifetime.enter_context(training_state_variant(original_prefill.__code__.co_filename))
    function = gdn.ChunkGatedDeltaRuleFunction
    original_forward, original_backward = function.forward, function.backward
    original_recurrence = gdn.chunk_gated_delta_rule_fwd_h
    capture = ContextVar("mate_gdn_state_capture", default=None)
    reuse = ContextVar("mate_gdn_state_reuse", default=None)

    @wraps(original_forward)
    def forward(ctx, *args, **kwargs):
        # In the ordinary forward pass, retaining states for all microbatches
        # would multiply activation memory. Build them during backward replay.
        if backward_task_id() < 0 or not any(ctx.needs_input_grad[:5]):
            return original_forward(ctx, *args, **kwargs)
        state = []
        marker = capture.set(state)
        try:
            output = original_forward(ctx, *args, **kwargs)
            if state:
                if len(state) != 2 or len(ctx.to_save) != 15:
                    raise RuntimeError("Unexpected FLA checkpoint state format.")
                ctx.save_for_backward(*ctx.to_save, *state)
                ctx.qwen36_mate_state = True
                counts["mate_state_saved"] += 1
            return output
        finally:
            capture.reset(marker)

    @wraps(original_backward)
    def backward(ctx, *args, **kwargs):
        if not getattr(ctx, "qwen36_mate_state", False):
            return original_backward(ctx, *args, **kwargs)
        saved = ctx.saved_tensors
        marker = reuse.set((saved[2], saved[5], saved[-2], saved[-1]))
        try:
            return original_backward(_OriginalSavedTensors(ctx, saved[:-2]), *args, **kwargs)
        finally:
            reuse.reset(marker)

    @wraps(original_recurrence)
    def recurrence(*args, **kwargs):
        state = reuse.get()
        if state is None:
            return original_recurrence(*args, **kwargs)
        k, g, h, value = state
        if kwargs["k"].data_ptr() != k.data_ptr() or kwargs["g"].data_ptr() != g.data_ptr():
            raise RuntimeError("MATE GDN state belongs to a different checkpoint invocation.")
        if kwargs["output_final_state"] or kwargs["state_v_first"]:
            raise RuntimeError("MATE GDN state uses the packed K-first layout.")
        counts["mate_state_reused"] += 1
        return h, value, None

    def prefill(*, chunk_indices, **kwargs):
        state = capture.get()
        if state is None:
            return original_prefill(**kwargs)
        cu = kwargs["cu_seqlens"]
        offsets = prepare_chunk_offsets(cu, 64).to(dtype=cu.dtype)
        output, h, final, value = special_prefill(
            **kwargs, output_h=True, chunk_offsets=offsets, chunk_count=len(chunk_indices),
        )
        state.extend((h, value))
        return output, h, final

    function.forward = staticmethod(forward)
    function.backward = staticmethod(backward)
    gdn.chunk_gated_delta_rule_fwd_h = recurrence

    def restore():
        function.forward = staticmethod(original_forward)
        function.backward = staticmethod(original_backward)
        gdn.chunk_gated_delta_rule_fwd_h = original_recurrence
        lifetime.close()

    return prefill, restore
