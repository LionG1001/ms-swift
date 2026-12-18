"""Compute the RMSNorm input and weight gradients from the same reads."""
import torch
import triton
import triton.language as tl
from qwen_residual_rows import _residual_rows
from qwen_runtime import VERIFY_WARMUP


@triton.jit
def _rows(x, upstream, inv, gamma, dx, partial, stride: tl.constexpr, count: tl.constexpr, width: tl.constexpr,
          tile: tl.constexpr):
    lane = tl.arange(0, width)
    group = tl.program_id(0)
    weight = tl.load(gamma + lane).to(tl.float32)
    total = tl.full((width, ), 0., tl.float32)
    for step in range(count // tile):
        row = group * tile + tl.arange(0, tile) + step * stride * tile
        pos = row[:, None] * width + lane[None, :]
        rstd = tl.load(inv + row)
        activations = tl.load(x + pos).to(tl.float32)
        dy = tl.load(upstream + pos).to(tl.float32)
        unit = activations * rstd[:, None]
        g = dy * weight[None, :]
        dot = tl.sum(g * unit, axis=1) * (1. / width)
        grad = rstd[:, None] * (g - unit * dot[:, None])
        tl.store(dx + pos, grad.to(tl.bfloat16, fp_downcast_rounding='rtne'))
        total += tl.sum(dy * unit, axis=0)
    tl.store(partial + group * width + lane, total)


@triton.jit
def _finish(parts, dw, width: tl.constexpr, count: tl.constexpr, block: tl.constexpr):
    col = tl.program_id(0) * block + tl.arange(0, block)
    i = tl.arange(0, count)[:, None] * width + col[None, :]
    grad = tl.sum(tl.load(parts + i), axis=0)
    tl.store(dw + col, grad.to(tl.bfloat16, fp_downcast_rounding='rtne'))


def wide(dy, x, inv, gamma, n, tile, warps, identity=None):
    cols = gamma.numel()
    groups = x.numel() // (n * cols)
    dx, dw = torch.empty_like(x), torch.empty_like(gamma)
    partial = x.new_empty((groups, cols), dtype=torch.float32)
    if identity is None:
        _rows[(groups, )](x, dy, inv, gamma, dx, partial, groups, n, cols, tile, num_warps=warps)
    else:
        _residual_rows[(groups, )](identity, x, dy, inv, gamma, dx, partial, groups, n, cols, tile, num_warps=warps)
    _finish[(cols // 4, )](partial, dw, cols, groups, 4, num_warps=4)
    return dx, dw


def _eligible(dy, x, inv, gamma, margin, centered):
    return (not centered and not margin and x.device.type == 'musa' and x.ndim in (2, 3) and x.shape[-1] == 2048
            and x.numel() == dy.numel() == 16384 * 2048 and dy.shape[-1] == 2048 and gamma.shape == (2048, )
            and inv.numel() == 16384 and dy.dtype == x.dtype == gamma.dtype == torch.bfloat16
            and inv.dtype == torch.float32 and all(t.device == x.device and t.is_contiguous()
                                                   for t in (dy, x, gamma, inv)))


def _relative(result, expected):
    if result.shape != expected.shape or result.dtype != expected.dtype:
        raise RuntimeError('Unexpected TE RMSNorm gradient layout')
    num, den = [], []
    for actual, ref in zip(result.view(-1).split(1 << 20), expected.view(-1).split(1 << 20), strict=True):
        y = ref.float()
        num.append((actual.float() - y).square().sum())
        den.append(y.square().sum())
    return float((torch.stack(num).sum() / torch.stack(den).sum().clamp_min(1.e-30)).sqrt())


def install():
    import atexit
    import os
    import transformer_engine.pytorch.module.layernorm_linear as projection
    import transformer_engine.pytorch.ops.basic.rmsnorm as basic
    from collections import Counter

    if getattr(basic.rmsnorm_bwd, '_qwen_wide', False):
        return
    counts = Counter()
    rank = os.environ.get('RANK', '?')

    bridge = None
    if os.environ.get('QWEN_RESIDUAL') == '1':
        import qwen_residual as bridge
        bridge.install()

    def wrap(op, name):

        def apply(dy, x, inv, gamma, margin, centered):
            if not _eligible(dy, x, inv, gamma, margin, centered):
                counts[name + '_other'] += 1
                return op(dy, x, inv, gamma, margin, centered)
            identity = bridge.consume(x, name) if bridge else None
            dx, dw = wide(dy, x, inv, gamma, 64, 1, 8, identity)
            if VERIFY_WARMUP and identity is not None:
                bridge.verify(name, (dx, dw), lambda: wide(dy, x, inv, gamma, 64, 1, 8), identity)
            if VERIFY_WARMUP and not counts[name]:
                ref_x, ref_w = op(dy, x, inv, gamma, margin, centered)
                raw = dx if identity is None else wide(dy, x, inv, gamma, 64, 1, 8)[0]
                err_x, err_w = _relative(raw, ref_x), _relative(dw, ref_w)
                print(f'QWEN_WIDE_CHECK rank={rank} op={name} dx={err_x} dw={err_w}', flush=True)
                if not (err_x <= .001 and err_w <= .005):
                    raise RuntimeError('RMSNorm gradients outside reference tolerance')
            counts[name] += 1
            return dx, dw

        apply._qwen_wide = True
        return apply

    class ProjectionOps:
        # Scope the second entry point to LayerNormLinear, leaving the global extension intact.
        def __init__(self, original):
            self.original = original
            self.rmsnorm_bwd = wrap(original.rmsnorm_bwd, 'projection')

        def __getattr__(self, name):
            return getattr(self.original, name)

    projection.tex = ProjectionOps(projection.tex)
    basic.rmsnorm_bwd = wrap(basic.rmsnorm_bwd, 'basic')
    atexit.register(lambda: print(f'QWEN_WIDE_NORM rank={rank} counts={dict(counts)}', flush=True))
