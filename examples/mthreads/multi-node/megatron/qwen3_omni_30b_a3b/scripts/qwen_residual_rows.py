import triton
import triton.language as tl


@triton.jit
def _residual_rows(identity, x, upstream, inv, gamma, dx, partial, stride: tl.constexpr, count: tl.constexpr,
                   width: tl.constexpr, tile: tl.constexpr):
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
        rounded = grad.to(tl.bfloat16, fp_downcast_rounding='rtne').to(tl.float32)
        skip = tl.load(identity + pos).to(tl.float32)
        tl.store(dx + pos, (skip + rounded).to(tl.bfloat16, fp_downcast_rounding='rtne'))
        total += tl.sum(dy * unit, axis=0)
    tl.store(partial + group * width + lane, total)
