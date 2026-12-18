"""Rematerialize the FC2 input after its input gradient and before its weight gradient."""
import atexit
import os
import torch
import triton
import triton.language as tl
import weakref
from collections import Counter
from contextvars import ContextVar
from functools import wraps

_pending = ContextVar('omni_fc2', default=None)
_upstream = ContextVar('omni_activation_gradient', default=None)
_stats = Counter()


class Replay(torch.autograd.Function):

    @staticmethod
    def forward(ctx, source, weights, upstream):
        if upstream.shape != (source.shape[0], 768) or upstream.dtype != source.dtype or not upstream.is_contiguous():
            raise RuntimeError('Expected contiguous BF16 FC2 gradient')
        result = torch.empty_like(upstream)
        dx, dw = torch.empty_like(source), torch.empty_like(weights)
        _both[(source.shape[0], )](result, source, weights, upstream, dx, dw, 768, 1024, num_warps=4)
        # Save the exact dgrad tensor too, so a replaced or mutated
        # upstream gradient cannot silently reuse these derivatives.
        ctx.save_for_backward(upstream, dx, dw)
        _stats['fused'] += 1
        return result

    @staticmethod
    def backward(ctx, grad):
        upstream, dx, dw = ctx.saved_tensors
        if grad.shape != upstream.shape or grad.stride() != upstream.stride() or grad.data_ptr() != upstream.data_ptr():
            raise RuntimeError('FC2 gradient changed after activation replay')
        _stats['joined'] += 1
        return dx, dw, None


def install():
    from megatron.core.tensor_parallel.random import CheckpointWithoutOutput as Checkpoint
    from megatron.core.transformer.moe import experts
    from qwen_weighted_swiglu import _supported
    from transformer_engine.pytorch.module import grouped_linear as te
    discard = Checkpoint.discard_output_and_register_recompute
    linear = te._GroupedLinear
    if getattr(linear.backward, '_omni_replay', False):
        return
    backward = linear.backward
    gemm = te.general_grouped_gemm
    act = experts.weighted_bias_swiglu_impl
    rank = os.environ.get('RANK', '?')

    @wraps(act)
    def replay(source, bias, weights, fp8_input_store=False):
        grad = _upstream.get()
        if grad is not None and _supported(source, bias, weights, fp8_input_store):
            return Replay.apply(source, weights, grad)
        return act(source, bias, weights, fp8_input_store)

    @wraps(discard)
    def release(self, hook_tensor):
        fn = getattr(self, 'run_function', None)
        if getattr(fn, '__name__', None) != 'bias_act_func':
            return discard(self, hook_tensor)
        ctx = hook_tensor.grad_fn
        eligible = (
            isinstance(ctx, linear._backward_cls) and ctx.num_gemms == 32 and ctx.requires_dgrad
            and ctx.weights_requires_grad and ctx.weights_shape_1 == 768 and ctx.activation_dtype == torch.bfloat16
            and not (ctx.fp8 or ctx.debug or ctx.cpu_offloading or ctx.use_bias or ctx.save_original_input)
            and (ctx.wgrad_store is None or not ctx.wgrad_store.delay_wgrad_compute()) and len(self.outputs) == 1
            and self.outputs[0].shape == (hook_tensor.shape[0], 768) and hook_tensor.shape[1:] == (2048, ))
        if not _stats:
            print(f'QWEN_FC2_REPLAY rank={rank} eligible={eligible} fn={type(ctx)}', flush=True)
        if not eligible:
            _stats['fallback'] += 1
            return discard(self, hook_tensor)
        # Let Megatron discard its output and install the ordinary hook.
        # Queue the callback on this exact FC2 backward node until dgrad completes.
        # The hook belongs to the tensor originating at this node. Keep only
        # a weak reference so it cannot extend the node's lifetime.
        original = self._recompute
        node = weakref.ref(ctx)

        def enqueue(grad):
            node()._omni_replay = original

        self._recompute = enqueue
        try:
            discard(self, hook_tensor)
        finally:
            del self._recompute
        _stats['queued'] += 1

    @wraps(backward)
    def run(ctx, grad_output):
        callback = getattr(ctx, '_omni_replay', None)
        if callback is None:
            return backward(ctx, grad_output)
        del ctx._omni_replay
        work = [callback]
        token = _pending.set(work)
        try:
            result = backward(ctx, grad_output)
            if work:
                raise RuntimeError('Missing FC2 dgrad')
            return result
        finally:
            _pending.reset(token)

    @wraps(gemm)
    def project(a, b, out, *args, **kwargs):
        work = _pending.get()
        # The pinned TE backward materializes the input splits as views.
        # Only wgrad consumes their storage. Dgrad uses weights and grad_output.
        if not work:
            return gemm(a, b, out, *args, **kwargs)
        if kwargs.get('layout') != 'NN' or not kwargs.get('grad') or len(out) != 1:
            raise RuntimeError('Expected grouped dgrad before wgrad')
        result = gemm(a, b, out, *args, **kwargs)
        token = _upstream.set(out[0])
        try:
            work.pop()(None)
        finally:
            _upstream.reset(token)
        return result

    Checkpoint.discard_output_and_register_recompute = release
    run._omni_replay = True
    linear.backward = staticmethod(run)
    te.general_grouped_gemm = project
    experts.weighted_bias_swiglu_impl = replay
    atexit.register(lambda: print(f'QWEN_FC2_REPLAY rank={rank} counts={dict(_stats)}', flush=True))


@triton.jit
def _both(output, source, weights, upstream, dx, dw, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, block)
    active = column < width
    offset = row * (2 * width) + column
    gate = tl.load(source + offset, active, 0).to(tl.float32)
    up = tl.load(source + offset + width, active, 0).to(tl.float32)
    grad = tl.load(upstream + row * width + column, active, 0).to(tl.float32)
    weight = tl.load(weights + row).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    weighted_grad = grad * weight
    tl.store(output + row * width + column, (silu * up) * weight, active)
    dgate = ((weighted_grad * sigmoid) * (1 + gate * (1 - sigmoid))) * up
    tl.store(dx + offset, dgate, active)
    tl.store(dx + offset + width, weighted_grad * silu, active)
    tl.store(dw + row, tl.sum((silu * up) * grad, axis=0))
