"""Overlap the router VJP with EP4 input gradient folding. No global gradient queue."""
import atexit
import os
import torch
import triton
import triton.language as tl
from collections import Counter
from functools import wraps
from qwen_runtime import VERIFY_WARMUP


@triton.jit
def _route_grad(mask, index, dp, result, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    selected = tl.load(mask + pos)
    slot = tl.cumsum(selected.to(tl.int32), 1) - 1
    source = tl.load(index + row[:, None] * 8 + slot, selected, 0)
    grad = tl.load(dp + source, selected, 0.)
    tl.store(result + pos, grad)


_counts = Counter()


class Join(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, state):
        ctx.state = state
        return hidden

    @staticmethod
    def backward(ctx, dr):
        item = ctx.state.pop('pending', None)
        if item is None:
            return dr, None
        arena, event, order, version, ref, tensors = item
        stream = torch.musa.current_stream(dr.device)
        stream.wait_event(event)
        if (not dr.is_contiguous() or dr.shape != (8192, 2, 2048) or dr.dtype != torch.bfloat16
                or dr.device != arena.device or arena.writer is not None or arena.packet_calls[1] != version + 1
                or arena.join_state is not ctx.state):
            raise RuntimeError('Bad router gradient, order, or ownership')
        dx = torch.empty_like(dr)
        arena.check(
            arena.lib.finish_join(arena.handle, order.data_ptr(), dr.data_ptr(), dx.data_ptr(), stream.musa_stream))
        arena.done.record(stream)
        arena.last_stream = stream.musa_stream
        arena.join_state = None
        if ref is not None:
            arena.check_completion()
            if not torch.equal(dx.view(torch.int16), (dr + ref.view_as(dr)).view(torch.int16)):
                raise RuntimeError('Joined EP4 gradients differ from BF16 reference')
            _counts['checked'] += 1
        arena.fold_calls[1] += 1
        _counts['joined'] += 1
        return dx, None


def install():
    from megatron.core.transformer.moe.moe_layer import MoELayer

    original = MoELayer.route
    if getattr(original, '_qwen_route_overlap', False):
        return

    @wraps(original)
    def route(self, hidden_states, *args, **kwargs):
        disp = self.token_dispatcher
        arena = getattr(disp, '_qwen_fanout', None)
        disp._qwen_route_state = None
        if (arena is None or not arena.route_ipc or not arena.skip_empty or arena.rows != 16384 or arena.order is None
                or not torch.is_grad_enabled() or not self.training or not hidden_states.requires_grad
                or not hidden_states.is_contiguous() or hidden_states.dtype != torch.bfloat16
                or hidden_states.shape != (8192, 2, 2048) or self.config.moe_latent_size
                or self.config.moe_shared_expert_intermediate_size or self.moe_layer_recompute):
            return original(self, hidden_states, *args, **kwargs)
        state = {'ptr': hidden_states.data_ptr()}
        probs, mask = original(self, Join.apply(hidden_states, state), *args, **kwargs)
        if probs.requires_grad:
            disp._qwen_route_state = state
        return probs, mask

    route._qwen_route_overlap = True
    MoELayer.route = route
    rank = os.environ.get('RANK', '?')
    atexit.register(lambda: print(f'QWEN_ROUTE_JOIN rank={rank} counts={dict(_counts)}', flush=True))


def run(arena, state, order, mapping, mask, dy, dp):
    from qwen_compact_permutation import _unpack_grad
    if (arena.join_state is not None or 'pending' in state or mask.shape != (65536, 32) or not mask.is_contiguous()
            or order is None or dy.ndim != 2 or dy.size(1) != 2048 or dp.shape != (dy.size(0), )
            or dy.dtype != torch.bfloat16 or dp.dtype != dy.dtype or mapping.shape != (65536, 8)
            or mapping.dtype != torch.int64 or not mapping.is_contiguous() or not arena.skip_empty
            or any(t.device != arena.device for t in (mapping, mask, dy, dp, order)) or arena.writer is not None):
        raise RuntimeError('Bad reverse EP4 inputs')
    dy = dy.contiguous()
    dp = dp.contiguous()
    ref = None
    if VERIFY_WARMUP and _counts['checked'] < 8:
        ref, packed = arena.fold(mapping, dy, dp, order=order)
        arena.fold_calls[1] -= 1
        prob = torch.empty_like(mask, dtype=dp.dtype)
        _unpack_grad[(1024, )](mask, packed, prob, 65536, 64)
    stream = torch.musa.current_stream(arena.device)
    aux = arena.join_stream
    aux.wait_stream(stream)
    if arena.last_stream is not None and arena.last_stream != stream.musa_stream:
        aux.wait_event(arena.done)
    arena.join_state = state
    # Existing storage stays alive through finish_join. The packet path
    # writes into its own arena until this node consumes the final result.
    arena.check(arena.lib.begin_join(arena.handle, mapping.data_ptr(), dy.data_ptr(), dy.size(0), aux.musa_stream))
    event = aux.record_event()
    state['pending'] = (arena, event, order, arena.packet_calls[1], ref, (mapping, dy))
    dense = torch.empty_like(mask, dtype=dp.dtype)
    _route_grad[(1024, )](mask, mapping, dp, dense, 64)
    if ref is not None and not torch.equal(prob.view(torch.int16), dense.view(torch.int16)):
        raise RuntimeError('EP4 routing probability gradients changed')
    _counts['queued'] += 1
    return None, None, dense, None, None
