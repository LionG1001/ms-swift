"""Use native BHSD gradient buffers for Omni's dense BF16 attention."""

import atexit
import os
import torch
from functools import wraps


def _supported(ctx, upstream):
    q, k, v, output, _, _ = ctx.saved_tensors
    return (
        q.device.type == 'musa'
        and q.shape == output.shape == upstream.shape == (2, 8192, 32, 128)
        and k.shape == v.shape == (2, 8192, 4, 128)
        and all(
            tensor.device == q.device and tensor.dtype == torch.bfloat16 and tensor.stride(-1) == 1
            for tensor in (q, k, v, upstream)
        )
        and ctx.causal
        and ctx.dropout_p == 0
        and ctx.window_size in ((-1, -1), (-1, 0))
        and ctx.softcap == 0
        and ctx.alibi_slopes is None
    )


def _backward(operation, ctx, upstream):
    q, k, v, output, lse, rng = ctx.saved_tensors
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    assert q.is_contiguous() and k.is_contiguous(), (q.stride(), k.stride())
    dq, dk, dv = (torch.empty_like(tensor, memory_format=torch.contiguous_format) for tensor in (q, k, v))
    if not getattr(_backward, 'reported', False):
        print(f'STRIDE36 rank={os.environ["RANK"]} out={output.stride()} dy={upstream.stride()}', flush=True)
        _backward.reported = True
    gradients = operation(
        upstream.transpose(1, 2),
        q,
        k,
        v,
        output.transpose(1, 2),
        lse.contiguous(),
        dq,
        dk,
        dv,
        ctx.alibi_slopes,
        ctx.dropout_p,
        ctx.softmax_scale,
        ctx.causal,
        *ctx.window_size,
        ctx.softcap,
        ctx.deterministic,
        rng,
        None,
    )
    return (*(gradient.transpose(1, 2) for gradient in gradients), *([None] * 9))


def install():
    _install37()
    _install39()
    rank = os.environ.get('RANK', '?')
    try:
        from flash_attn.backends.musa import _resolve_extension_op
        from flash_attn.flash_attn_interface import FlashAttnFunc

        native_backward = _resolve_extension_op('dense_bwd')
    except (ImportError, AttributeError, RuntimeError) as error:
        print(f'QWEN_FLASH_DIRECT_BWD rank={rank} unavailable: {error}', flush=True)
        return

    original = FlashAttnFunc.backward
    if getattr(original, '_qwen_flash_direct_bwd', False):
        return
    hits = 0

    @wraps(original)
    def backward(ctx, upstream, *args):
        nonlocal hits
        if upstream is None or torch.is_grad_enabled() or len(ctx.saved_tensors) != 6 or not _supported(ctx, upstream):
            return original(ctx, upstream, *args)
        gradients = _backward(native_backward, ctx, upstream)
        hits += 1
        if hits == 1:
            print(f'QWEN_FLASH_DIRECT_BWD rank={rank} active', flush=True)
        return gradients

    backward._qwen_flash_direct_bwd = True
    FlashAttnFunc.backward = staticmethod(backward)
    atexit.register(lambda: print(f'QWEN_FLASH_DIRECT_BWD rank={rank} hits={hits}', flush=True))


import torch, triton, triton.language as tl


@triton.jit
def _rmsjoint(X, D, S, W, Y, P, B: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * B + tl.arange(0, B)
    c = tl.arange(0, 128)
    i = r[:, None] * 128 + c[None, :]
    inv = tl.load(S + r).to(tl.float32)
    z = tl.load(X + i).to(tl.float32) * inv[:, None]
    g = tl.load(D + i).to(tl.float32)
    a = g * tl.load(W + c).to(tl.float32)[None, :]
    avg = tl.sum(z * a, 1) * (1.0 / 128.0)
    tl.store(Y + i, (a - z * avg[:, None]) * inv[:, None])
    tl.store(P + pid * 128 + c, tl.sum(z * g, 0))


@triton.jit
def _rmslast(P, Y, N: tl.constexpr, K: tl.constexpr):
    c = tl.program_id(0) * K + tl.arange(0, K)
    a = tl.full([128, K], 0, tl.float32)
    for j in range(N // 128):
        r = j * 128 + tl.arange(0, 128)
        a += tl.load(P + r[:, None] * 128 + c[None, :])
    tl.store(Y + c, tl.sum(a, 0))


def joint(d, x, s, w, b, nw):
    n = x.shape[0] // b
    dx = torch.empty_like(x)
    dw = torch.empty_like(w)
    p = x.new_empty((n, 128), dtype=torch.float32)
    _rmsjoint[(n,)](x, d, s, w, dx, p, b, num_warps=nw)
    _rmslast[(32,)](p, dw, n, 4, num_warps=4)
    return dx, dw


def _install37():
    import transformer_engine.pytorch.ops.basic.rmsnorm as op

    original = op.rmsnorm_bwd
    count = [0, 0]

    def old(d, x, s, w, margin, zero):
        if not (
            x.shape == (16384, 2048)
            and not zero
            and d.shape == x.shape
            and w.shape == (2048,)
            and x.dtype == d.dtype == w.dtype == torch.bfloat16
            and s.dtype == torch.float32
            and s.numel() == 16384
            and all(t.is_contiguous() for t in (x, d, s, w))
        ):
            return original(d, x, s, w, margin, zero)
        if pending77:
            if count[0] < 4:
                ref77 = pending77[0][1] + d
            dx, dw = fused77(d, x, s, w)
            if count[0] < 4:
                d = ref77
        else:
            dx, dw = wide38(d, x, s, w, 32, 4)
        if count[0] < 4:
            rx, rw = original(d, x, s, w, margin, zero)
            assert (dx.dtype, dw.dtype) == (rx.dtype, rw.dtype)
            num = den = 0.0
            for a, b in zip(dx.split(2048), rx.split(2048)):
                num += (a.float() - b.float()).square().sum().item()
                den += b.float().square().sum().item()
            err = (num / max(den, 1e-30)) ** 0.5
            ew = ((dw.float() - rw.float()).norm() / rw.float().norm().clamp_min(1e-30)).item()
            print(f'WIDE38 rank={rank} idx={count[0]} dx={err} dw={ew}', flush=True)
            assert err < 0.001 and ew < 0.005
            count[1] += 1
        count[0] += 1
        return dx, dw

    atexit.register(lambda: print(f'WIDE38 rank={rank} hits={count}', flush=True))
    hits = [0, 0]
    rank = int(os.environ['RANK'])

    def apply(d, x, s, w, margin, zero):
        if not (
            x.shape in ((524288, 128), (65536, 128))
            and not zero
            and d.shape == x.shape
            and w.shape == (128,)
            and x.dtype == d.dtype == w.dtype == torch.bfloat16
            and s.dtype == torch.float32
            and s.numel() == x.shape[0]
            and all(t.is_contiguous() for t in (x, d, s, w))
        ):
            return old(d, x, s, w, margin, zero)
        j = int(x.shape[0] == 65536)
        dx, dw = joint(d, x, s, w, 32, 4)
        if not hits[j]:
            rx, rw = old(d, x, s, w, margin, zero)
            assert (dx.dtype, dw.dtype) == (rx.dtype, rw.dtype)
            num = den = 0.0
            for a, b in zip(dx.split(8192), rx.split(8192)):
                num += (a.float() - b.float()).square().sum().item()
                den += b.float().square().sum().item()
            err = (num / max(den, 1e-30)) ** 0.5
            ew = ((dw.float() - rw.float()).norm() / rw.float().norm().clamp_min(1e-30)).item()
            print(f'NORM37 rank={rank} part={j} dx={err} dw={ew}', flush=True)
            assert err < 0.001 and ew < 0.005
        hits[j] += 1
        return dx, dw

    op.rmsnorm_bwd = apply
    import transformer_engine.pytorch.module.layernorm_linear as ln

    class LocalTex:
        def __init__(self, impl):
            self.impl = impl

        def __getattr__(self, name):
            return getattr(self.impl, name)

        def rmsnorm_bwd(self, d, x, s, w, margin, zero):
            if not (
                d.numel() == x.numel() == 33554432
                and x.shape[-1] == w.numel() == 2048
                and s.numel() == 16384
                and not zero
                and d.dtype == x.dtype == w.dtype == torch.bfloat16
                and s.dtype == torch.float32
                and all(t.is_contiguous() for t in (d, x, s, w))
            ):
                other[2] += 1
                if other[2] == 1:
                    print(
                        f'MISS38 rank={rank} x={x.shape} d={d.shape} w={w.shape} s={s.shape} strides={d.stride(), x.stride()} types={d.dtype, x.dtype, w.dtype, s.dtype}',
                        flush=True,
                    )
                return self.impl.rmsnorm_bwd(d, x, s, w, margin, zero)
            dx, dw = wide38(d.view(-1, 2048), x.view(-1, 2048), s, w, 32, 4)
            dx = dx.view_as(x)
            if other[0] < 4:
                rx, rw = self.impl.rmsnorm_bwd(d, x, s, w, margin, zero)
                assert (dx.shape, dw.shape, dx.dtype, dw.dtype) == (rx.shape, rw.shape, rx.dtype, rw.dtype)
                num = den = 0.0
                for a, b in zip(dx.view(-1).split(2097152), rx.view(-1).split(2097152)):
                    num += (a.float() - b.float()).square().sum().item()
                    den += b.float().square().sum().item()
                err = (num / max(den, 1e-30)) ** 0.5
                ew = ((dw.float() - rw.float()).norm() / rw.float().norm().clamp_min(1e-30)).item()
                print(f'PROJ38 rank={rank} idx={other[0]} dx={err} dw={ew}', flush=True)
                assert err < 0.001 and ew < 0.005
                other[1] += 1
            other[0] += 1
            return dx, dw

    other = [0, 0, 0]
    ln.tex = LocalTex(ln.tex)
    atexit.register(lambda: print(f'PROJ38 rank={rank} hits={other}', flush=True))
    atexit.register(lambda: print(f'NORM37 rank={rank} hits={hits}', flush=True))


import torch, triton, triton.language as tl


@triton.jit
def _wide38(X, D, S, W, Y, P, B: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, 2048)
    w = tl.load(W + c).to(tl.float32)
    dw = tl.full((2048,), 0, tl.float32)
    for j in range(0, B):
        r = pid + j * (16384 // B)
        i = r * 2048 + c
        inv = tl.load(S + r).to(tl.float32)
        z = tl.load(X + i).to(tl.float32) * inv
        g = tl.load(D + i).to(tl.float32)
        a = g * w
        avg = tl.sum(z * a, 0) * (1.0 / 2048.0)
        tl.store(Y + i, (a - z * avg) * inv)
        dw += z * g
    tl.store(P + pid * 2048 + c, dw)


@triton.jit
def _widelast(P, Y, N: tl.constexpr, K: tl.constexpr):
    c = tl.program_id(0) * K + tl.arange(0, K)
    a = tl.full([32, K], 0, tl.float32)
    for j in range(N // 32):
        r = j * 32 + tl.arange(0, 32)
        a += tl.load(P + r[:, None] * 2048 + c[None, :])
    tl.store(Y + c, tl.sum(a, 0))


def wide38(d, x, s, w, b, nw):
    n = x.shape[0] // b
    dx = torch.empty_like(x)
    dw = torch.empty_like(w)
    p = x.new_empty((n, 2048), dtype=torch.float32)
    _wide38[(n,)](x, d, s, w, dx, p, b, num_warps=nw)
    _widelast[(128,)](p, dw, n, 16, num_warps=4)
    return dx, dw


import torch, triton, triton.language as tl


@triton.jit
def _qkf39(X, W, Y, S, E: tl.constexpr, H: tl.constexpr, O: tl.constexpr):
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    c = tl.arange(0, 128)
    j = (r // H * 10 + O + r % H) * 128
    x = tl.load(X + j[:, None] + c[None, :]).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 128.0) + E)
    tl.store(S + r, inv)
    tl.store(Y + r[:, None] * 128 + c[None, :], (x * inv[:, None]) * tl.load(W + c).to(tl.float32)[None, :])


@triton.jit
def _qkb39(X, W, D, S, Y, P, V, H: tl.constexpr, O: tl.constexpr, A: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * 32 + tl.arange(0, 32)
    c = tl.arange(0, 128)
    j = (r // H * 10 + O + r % H) * 128
    inv = tl.load(S + r).to(tl.float32)
    z = tl.load(X + j[:, None] + c[None, :]).to(tl.float32) * inv[:, None]
    g = tl.load(D + r[:, None] * 128 + c[None, :]).to(tl.float32)
    a = g * tl.load(W + c).to(tl.float32)[None, :]
    avg = tl.sum(z * a, 1) * (1.0 / 128.0)
    tl.store(Y + j[:, None] + c[None, :], (a - z * avg[:, None]) * inv[:, None])
    tl.store(P + pid * 128 + c, tl.sum(z * g, 0))
    if H == 1:
        v = tl.load(V + ((r // 8) * A + ((r // 4) % 2) * B + (r % 4) * C)[:, None] + c[None, :])
        tl.store(Y + j[:, None] + 128 + c[None, :], v)


@triton.jit
def _last39(P, Y, N: tl.constexpr):
    c = tl.program_id(0) * 4 + tl.arange(0, 4)
    a = tl.full([128, 4], 0, tl.float32)
    for j in range(N // 128):
        r = j * 128 + tl.arange(0, 128)
        a += tl.load(P + r[:, None] * 128 + c[None, :])
    tl.store(Y + c, tl.sum(a, 0))


def f39(x, w, h, e):
    y = x.new_empty((8192, 2, 4 * h, 128))
    s = x.new_empty(65536 * h, dtype=torch.float32)
    _qkf39[(2048 * h,)](x, w, y, s, e, h, 0 if h == 8 else 8, num_warps=4)
    return y, s


def b39(x, w, d, s, y, v, h):
    n = 2048 * h
    p = s.new_empty((n, 128))
    dw = torch.empty_like(w)
    _qkb39[(n,)](x, w, d.contiguous(), s, y, p, v, h, 0 if h == 8 else 8, *v.stride()[:3], num_warps=4)
    _last39[(32,)](p, dw, n, num_warps=4)
    return dw


class QK39(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, e):
        ctx.e = e
        q, u = f39(x, a, 8, e)
        k, t = f39(x, b, 1, e)
        ctx.save_for_backward(x, a, b, u, t)
        return q, k, x.view(8192, 2, 4, 10, 128)[:, :, :, 9, :]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, a, b, u, t = ctx.saved_tensors
        y = torch.empty_like(x)
        assert dv.stride(-1) == 1
        da = b39(x, a, dq, u, y, dv, 8)
        db = b39(x, b, dk, t, y, dv, 1)
        if not _cnt39[1]:
            import transformer_engine_torch as tex

            errs = []
            for h, w, d, got in [(1, b, dk, db), (8, a, dq, da)]:
                offset = 0 if h == 8 else 8
                xx = x.view(-1, 10, 128)[:, offset : offset + h].contiguous().view(-1, 128)
                from transformer_engine.pytorch.ops.basic.rmsnorm import TE_DType

                yy, _, rr = tex.rmsnorm_fwd(xx, w, ctx.e, None, None, TE_DType[x.dtype], 0, False)
                del yy
                dx, dw = tex.rmsnorm_bwd(d.contiguous().view(-1, 128), xx, rr, w, 0, False)
                errs.extend(
                    [_error39(y.view(-1, 10, 128)[:, offset : offset + h], dx.view(-1, h, 128)), _error39(got, dw)]
                )
                del dx, dw, xx, rr
            assert torch.equal(y.view(8192, 2, 4, 10, 128)[:, :, :, 9, :], dv)
            print(f'QKB39 rank={os.environ["RANK"]} errs={errs}', flush=True)
            assert max(errs) < 0.005 and all(0 <= v < 0.005 for v in errs)
        _cnt39[1] += 1
        return y, da, db, None


_cnt39 = [0, 0, 0]


def _error39(a, b):
    n = d = 0.0
    for i, j in zip(a.split(1024), b.split(1024)):
        n += (i.float() - j.float()).square().sum().item()
        d += j.float().square().sum().item()
    return (n / max(d, 1e-30)) ** 0.5


def _install39():
    from megatron.core.transformer.attention import SelfAttention, apply_module
    import qwen_mrope as mr

    forward = SelfAttention.forward

    @wraps(forward)
    def withfreq(self, *args, **kw):
        f = kw.get('rotary_pos_emb', args[4] if len(args) > 4 else None)
        if isinstance(f, tuple):
            assert f[0] is f[1]
            f = f[0]
        self._freq40 = f
        try:
            return forward(self, *args, **kw)
        finally:
            self._freq40 = None

    SelfAttention.forward = withfreq
    orig = SelfAttention.get_query_key_value_tensors

    @wraps(orig)
    def get(self, hidden_states, key_value_states=None, output_gate=False, split_qkv=True):
        if (
            output_gate
            or not split_qkv
            or self.world_size != 1
            or hidden_states.shape != (8192, 2, 2048)
            or self.num_attention_heads_per_partition != 32
            or self.num_query_groups_per_partition != 4
            or self.config.test_mode
        ):
            _cnt39[2] += 1
            return orig(self, hidden_states, key_value_states, output_gate, split_qkv)
        a, b = self.q_layernorm, self.k_layernorm
        x, _ = apply_module(self.linear_qkv)(hidden_states)
        assert (
            x.is_contiguous()
            and x.shape == (8192, 2, 5120)
            and a.eps == b.eps
            and not a.zero_centered_gamma
            and not b.zero_centered_gamma
        )
        assert (
            x.dtype == a.weight.dtype == b.weight.dtype == torch.bfloat16
            and a.weight.numel() == b.weight.numel() == 128
        )
        f = self._freq40
        assert f.shape == (8192, 2, 1, 128) and not f.requires_grad
        saved = getattr(f, '_qwen_mrope_tables', None)
        if saved is None or saved[0] != f._version:
            saved = f._qwen_mrope_tables = (f._version, mr.coefficients(f))
        co, si = saved[1]
        q, k, v = QK40.apply(x, a.weight, b.weight, a.eps, co, si)
        q._rot40 = k._rot40 = (f, f._version)
        if not _cnt39[0]:
            with torch.no_grad():
                errs = []
                for h, w, z in [(8, a.weight, q), (1, b.weight, k)]:
                    yy, _ = f39(x, w, h, a.eps)
                    errs.append(_error39(z, mr.rotate_pairs(yy, co, si, 2048)))
                    del yy
                print(f'QKF40 rank={os.environ["RANK"]} errs={errs}', flush=True)
                assert torch.equal(v, x.view(8192, 2, 4, 10, 128)[:, :, :, 9, :]) and all(0 <= e < 0.001 for e in errs)
        _cnt39[0] += 1
        return q, k, v

    SelfAttention.get_query_key_value_tensors = get
    atexit.register(lambda: print(f'QK40 rank={os.environ["RANK"]} hits={_cnt39}', flush=True))


@triton.jit
def _qkf40(X, W, Y, S, CO, SI, E: tl.constexpr, H: tl.constexpr, O: tl.constexpr):
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    c = tl.arange(0, 64)
    j = (r // H * 10 + O + r % H) * 128
    i = j[:, None] + c[None, :]
    t = (r // (4 * H))[:, None] * 128 + c[None, :]
    x = tl.load(X + i).to(tl.float32)
    y = tl.load(X + i + 64).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, 1) * (1.0 / 128.0) + E)
    tl.store(S + r, inv)
    l = ((x * inv[:, None]) * tl.load(W + c).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    u = ((y * inv[:, None]) * tl.load(W + c + 64).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    o = (((r // (4 * H) % 2) * (4 * H) + r % (4 * H)) * 8192 + r // (8 * H))[:, None] * 128 + c[None, :]
    tl.store(
        Y + o,
        (l * tl.load(CO + t).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        - (u * tl.load(SI + t).to(tl.float32)).to(tl.bfloat16).to(tl.float32),
    )
    tl.store(
        Y + o + 64,
        (u * tl.load(CO + t + 64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        + (l * tl.load(SI + t + 64).to(tl.float32)).to(tl.bfloat16).to(tl.float32),
    )


@triton.jit
def _qkb40(
    X,
    W,
    D,
    S,
    Y,
    P,
    V,
    CO,
    SI,
    L: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    O: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * 32 + tl.arange(0, 32)
    c = tl.arange(0, 64)
    i = (r // H * 10 + O + r % H)[:, None] * 128 + c[None, :]
    t = (r // (4 * H))[:, None] * 128 + c[None, :]
    inv = tl.load(S + r).to(tl.float32)
    x = tl.load(X + i).to(tl.float32) * inv[:, None]
    y = tl.load(X + i + 64).to(tl.float32) * inv[:, None]
    off = (r // (8 * H) * L + (r // (4 * H) % 2) * M + (r % (4 * H)) * N)[:, None] + c[None, :]
    l = tl.load(D + off).to(tl.float32)
    u = tl.load(D + off + 64).to(tl.float32)
    g = (
        (
            (l * tl.load(CO + t).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            + (u * tl.load(SI + t + 64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    h = (
        (
            (u * tl.load(CO + t + 64).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            - (l * tl.load(SI + t).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    a = g * tl.load(W + c).to(tl.float32)[None, :]
    b = h * tl.load(W + c + 64).to(tl.float32)[None, :]
    avg = tl.sum(x * a + y * b, 1) * (1.0 / 128.0)
    tl.store(Y + i, (a - x * avg[:, None]) * inv[:, None])
    tl.store(Y + i + 64, (b - y * avg[:, None]) * inv[:, None])
    tl.store(P + pid * 128 + c, tl.sum(x * g, 0))
    tl.store(P + pid * 128 + c + 64, tl.sum(y * h, 0))
    if H == 1:
        vi = ((r // 8) * A + ((r // 4) % 2) * B + (r % 4) * C)[:, None] + c[None, :]
        tl.store(Y + i + 128, tl.load(V + vi))
        tl.store(Y + i + 192, tl.load(V + vi + 64))


@triton.jit
def _last40(P, Y, N: tl.constexpr):
    c = tl.program_id(0) * 4 + tl.arange(0, 4)
    a = tl.full([128, 4], 0, tl.float32)
    for j in range(N // 128):
        r = j * 128 + tl.arange(0, 128)
        a += tl.load(P + r[:, None] * 128 + c[None, :])
    tl.store(Y + c, tl.sum(a, 0))


def f40(x, w, h, e, co, si):
    y = x.new_empty((2, 4 * h, 8192, 128)).permute(2, 0, 1, 3)
    s = x.new_empty(65536 * h, dtype=torch.float32)
    _qkf40[(2048 * h,)](x, w, y, s, co, si, e, h, 0 if h == 8 else 8, num_warps=4)
    return y, s


def b40(x, w, d, s, y, v, h, co, si):
    n = 2048 * h
    p = s.new_empty((n, 128))
    dw = torch.empty_like(w)
    _qkb40[(n,)](x, w, d, s, y, p, v, co, si, *d.stride()[:3], h, 0 if h == 8 else 8, *v.stride()[:3], num_warps=4)
    _last40[(32,)](p, dw, n, num_warps=4)
    return dw


class QK40(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, e, co, si):
        ctx.e = e
        q, u = f40(x, a, 8, e, co, si)
        k, t = f40(x, b, 1, e, co, si)
        ctx.save_for_backward(x, a, b, u, t, co, si)
        return q, k, x.view(8192, 2, 4, 10, 128)[:, :, :, 9, :]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, a, b, u, t, co, si = ctx.saved_tensors
        y = torch.empty_like(x)
        assert dv.stride(-1) == 1
        assert dq.stride(-1) == dk.stride(-1) == 1
        da = b40(x, a, dq, u, y, dv, 8, co, si)
        db = b40(x, b, dk, t, y, dv, 1, co, si)
        if not _cnt39[1]:
            import qwen_mrope as mr

            ref = torch.empty_like(x)
            errs = []
            for h, w, d, got in [(1, b, dk, db), (8, a, dq, da)]:
                yy, ss = f39(x, w, h, ctx.e)
                del yy
                dw = b39(x, w, mr.rotate_pairs(d, co, si, 2048, backward=True), ss, ref, dv, h)
                errs.append(_error39(got, dw))
            errs.append(_error39(y, ref))
            print(f'QKB40 rank={os.environ["RANK"]} errs={errs}', flush=True)
            assert all(0 <= v < 0.001 for v in errs)
        _cnt39[1] += 1
        return y, da, db, None, None, None


@triton.jit
def _wide76(X, D, R, S, W, Y, P, B: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, 2048)
    w = tl.load(W + c).to(tl.float32)
    dw = tl.full((2048,), 0, tl.float32)
    for j in range(0, B):
        r = pid + j * (16384 // B)
        i = r * 2048 + c
        inv = tl.load(S + r).to(tl.float32)
        z = tl.load(X + i).to(tl.float32) * inv
        g = (tl.load(D + i).to(tl.float32) + tl.load(R + i).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        a = g * w
        avg = tl.sum(z * a, 0) * (1.0 / 2048.0)
        tl.store(Y + i, (a - z * avg) * inv)
        dw += z * g
    tl.store(P + pid * 2048 + c, dw)


pending77 = []
hit77 = [0, 0, 0]
atexit.register(lambda: print(f'NORM77 rank={os.environ["RANK"]} hits={hit77} pending={len(pending77)}', flush=True))


def fused77(d, x, s, w):
    dr, dx, version = pending77.pop()
    assert d.data_ptr() == dr.data_ptr() and dr._version == version and d.is_contiguous()
    n = 512
    y = torch.empty_like(x)
    dw = torch.empty_like(w)
    p = x.new_empty((n, 2048), dtype=torch.float32)
    _wide76[(n,)](x, d, dx, s, w, y, p, 32, num_warps=4)
    _widelast[(128,)](p, dw, n, 16, num_warps=4)
    hit77[1] += 1
    if hit77[2] < (18 if int(os.environ['RANK']) < 8 else 30):
        gold, gw = wide38(dx + d, x, s, w, 32, 4)
        assert torch.equal(gold.view(torch.int16), y.view(torch.int16)) and torch.equal(
            gw.view(torch.int16), dw.view(torch.int16)
        )
        hit77[2] += 1
    return y, dw
