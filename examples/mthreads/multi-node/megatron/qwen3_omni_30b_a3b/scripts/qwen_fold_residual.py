"""Merge the ordinary MoE residual into the last BF16 store of the forward EP sum."""
import atexit
import os
import torch
from collections import Counter
from contextvars import ContextVar
from functools import wraps
from qwen_runtime import VERIFY_WARMUP

SHAPE = (8192, 2, 2048)
current = ContextVar('qwen_fold_residual', default=None)
counts = Counter()


def install(cls):
    base = cls._forward_mlp

    @wraps(base)
    def mlp(self, hidden_states, *args, **kwargs):
        if (not getattr(self, '_qwen_residual', False) or not torch.is_grad_enabled() or not self.training
                or self.recompute_mlp or not hidden_states.requires_grad
                or getattr(self.mlp, 'moe_layer_recompute', False) or self.config.mlp_chunks_for_training > 1
                or hidden_states.shape != SHAPE or hidden_states.dtype != torch.bfloat16
                or not hidden_states.is_contiguous()):
            return base(self, hidden_states, *args, **kwargs)
        state = {'residual': hidden_states, 'dispatcher': self.mlp.token_dispatcher, 'used': False, 'completed': False}
        token = current.set(state)
        try:
            result = base(self, hidden_states, *args, **kwargs)
            if state['used'] != state['completed']:
                raise RuntimeError('No matching MoE residual for EP4')
            return result
        finally:
            current.reset(token)

    cls._forward_mlp = mlp

    def report():
        print(f"FOLD_RESIDUAL rank={os.environ['RANK']} counts={dict(counts)}", flush=True)

    atexit.register(report)


def forward(arena, x, index, dispatcher):
    state = current.get()
    if state is None or not arena.skip_empty or arena.rows != 16384 or arena.fold_calls[0] < 4:
        return arena.fold(index, x)[0]
    residual = state['residual']
    if (dispatcher is not state['dispatcher'] or state['used'] or x.device != residual.device
            or arena.writer is not None or arena.join_state is not None or x.dtype != torch.bfloat16 or x.ndim != 2
            or x.size(1) != 2048 or index.device != x.device or index.dtype != torch.int64 or not index.is_contiguous()
            or index.shape != (65536, 8)):
        raise RuntimeError('Unsupported EP4 residual path')
    x = x.contiguous()
    if VERIFY_WARMUP and counts['checked'] < 8:
        state['ref'] = arena.fold(index, x)[0]
        arena.fold_calls[0] -= 1
    y = x.new_empty((16384, 2048))
    stream = torch.musa.current_stream(x.device)
    if arena.last_stream is not None and arena.last_stream != stream.musa_stream:
        stream.wait_event(arena.done)
    arena.check(
        arena.lib.fold_add(arena.handle, index.data_ptr(), x.data_ptr(), x.size(0), arena.order.data_ptr(),
                           residual.data_ptr(), y.data_ptr(), stream.musa_stream))
    arena.done.record(stream)
    arena.last_stream = stream.musa_stream
    arena.fold_calls[0] += 1
    state.update(ptr=y.data_ptr(), used=True, version=residual._version)
    counts['fused'] += 1
    return y


def consume(ordinary, pair, residual, dropout):
    state = current.get()
    if state is None or not state['used']:
        return ordinary(pair, residual.detach(), dropout)
    result = pair[0]
    if (state['completed'] or result.data_ptr() != state['ptr'] or dropout or pair[1] is not None
            or state['residual'].data_ptr() != residual.data_ptr() or residual._version != state['version']):
        raise RuntimeError('Unexpected residual input after forward EP4')
    if 'ref' in state:
        ref = ordinary((state.pop('ref').view_as(result), None), residual.detach(), dropout)
        if not torch.equal(ref.view(torch.int16), result.view(torch.int16)):
            raise RuntimeError('EP4 output differs from the baseline residual')
        counts['checked'] += 1
    state['completed'] = True
    counts['consumed'] += 1
    return result
