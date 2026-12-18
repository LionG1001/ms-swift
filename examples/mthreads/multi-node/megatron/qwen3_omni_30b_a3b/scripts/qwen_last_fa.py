"""Last-block attention on shifted, supervised query windows. Attention inputs SBHD, outputs SB(H*D)."""
import os
import torch
from flash_attn.backends.musa import _bottom_right_causal_mask, _resolve_extension_op
from functools import lru_cache
from qwen_last_plan import N, S
from qwen_runtime import VERIFY_WARMUP

_capture = []
fwd, bwd = [_resolve_extension_op(op) for op in ('dense_fwd', 'dense_bwd')]
counts = [0, 0]
sparse = [0, 0]


@lru_cache(maxsize=2)
def mask(device, start):
    return _bottom_right_causal_mask(S - start, S, torch.bfloat16, device)


def restore(t, plan):
    return torch.cat((t[:plan.prefix], t.new_zeros((S - N, *t.shape[1:])), t[plan.prefix:]), dim=0)


def dense_output(value, plan):

    def record(grad):
        counts[1] += 1
        return grad

    counts[0] += 1
    out = plan.pick(value)
    out.register_hook(record)
    return out


class SparseFA(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, plan):
        ctx.plan = plan
        A, B = plan.prefix, plan.suffix
        assert q.shape == (8192, 2, 32, 128) and k.shape == v.shape == (8192, 2, 4, 128)
        q, k, v = (t.permute(1, 2, 0, 3).contiguous() for t in (q, k, v))
        assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q, k, v))
        target = q.new_empty((S, 2, 32, 128)).permute(1, 2, 0, 3)
        y, lse, rng = fwd(q, k, v, target, None, 0., 128**-.5, True, -1, 0, 0., False, None)
        assert y.data_ptr() == target.data_ptr() and y.stride() == target.stride()
        assert lse.numel() == 2 * 32 * S and lse.shape[:2] == (2, 32), lse.shape
        out = plan.pick(y.permute(2, 0, 1, 3))
        saved = [k, v]
        for start, end in ((0, A), (B, S)):
            saved.extend((q[:, :, start:end].contiguous(), lse[:, :, start:end].contiguous(), rng))
        ctx.save_for_backward(*saved, out)
        if VERIFY_WARMUP and counts[0] == 0 and os.environ.get('RANK') == '8':
            _capture.append(plan)
            _capture.extend(t.detach().cpu() for t in (q, k, v, out))
        counts[0] += 1
        sparse[0] += 1
        return out.flatten(2)

    @staticmethod
    def backward(ctx, grad):
        A, B = ctx.plan.prefix, ctx.plan.suffix
        k, v, q0, l0, r0, q1, l1, r1, out = ctx.saved_tensors
        dq = out.new_zeros((2, 32, S, 128))
        for start, end, offset, qi, lse, rng in ((B, S, A, q1, l1, r1), (0, A, 0, q0, l0, r0)):
            causal = start == 0
            ki, vi = k[:, :, :end], v[:, :, :end]
            span = slice(offset, offset + end - start)
            dy = grad[span].reshape(end - start, 2, 32, 128).permute(1, 2, 0, 3).contiguous()
            y = out[span].permute(1, 2, 0, 3).contiguous()
            buffers = [torch.empty_like(x, memory_format=torch.contiguous_format) for x in (qi, ki, vi)]
            u, w, z = bwd(dy, qi, ki, vi, y, lse.contiguous(), *buffers, None, 0., 128**-.5, causal, -1,
                          0 if causal else -1, 0., False, rng, None if causal else mask(qi.device, B))
            dq[:, :, start:end].copy_(u)
            if not causal:
                dk, dv = w, z
            else:
                dk[:, :, :end].add_(w)
                dv[:, :, :end].add_(z)
        if counts[1] == 0 and len(_capture) == 5:
            _capture.extend(t.detach().cpu() for t in (grad, dq, dk, dv))
        counts[1] += 1
        sparse[1] += 1
        return tuple(t.permute(2, 0, 1, 3) for t in (dq, dk, dv)) + (None, )


@torch.no_grad()
def replay():
    import json
    if not _capture:
        return
    plan, q, k, v, y, dy, dq, dk, dv = _capture
    dy = restore(dy.reshape(N, 2, 32, 128), plan)
    valid = plan.valid
    assert dy[~valid].count_nonzero().item() == 0
    q, k, v, dy = (x.to('musa') for x in (q, k, v, dy))
    target = q.new_empty((S, 2, 32, 128)).permute(1, 2, 0, 3)
    out, lse, rng = fwd(q, k, v, target, None, 0., 128**-.5, True, -1, 0, 0., False, None)
    grads = bwd(
        dy.permute(1, 2, 0, 3), q, k, v, out, lse.contiguous(), *[torch.empty_like(x) for x in (q, k, v)], None, 0.,
        128**-.5, True, -1, 0, 0., False, rng, None)

    def compare(a, b):
        a, b = a.double().flatten(), b.double().flatten()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        return dict(
            rel_l2=((a - b).norm() / b.norm().clamp_min(1e-30)).item(),
            max_abs=(a - b).abs().max().item(),
            bitwise=torch.equal(a, b),
            norm=b.norm().item())

    ref = out.permute(2, 0, 1, 3).cpu()
    errors = {'supervised': compare(restore(y, plan)[valid], ref[valid])}
    for name, actual, expected in zip(('dq', 'dk', 'dv'), (dq, dk, dv), grads):
        errors[name] = compare(actual, expected.cpu())
        if name != 'dq':
            errors[name + '_prefix'] = compare(actual[:, :, plan.prefix:plan.suffix],
                                               expected[:, :, plan.prefix:plan.suffix].cpu())
    print('LAST_REPLAY ' + json.dumps(errors, allow_nan=False), flush=True)
    _capture.clear()
    if not errors['supervised']['bitwise']:
        raise RuntimeError('Last-layer FA changed supervised forward positions')
