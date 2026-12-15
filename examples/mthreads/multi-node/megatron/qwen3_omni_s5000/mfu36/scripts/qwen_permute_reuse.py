"""Reuse the AllGather dispatcher's permutation for activations and routing weights."""

import os
import torch


def local_expert_columns(dispatcher, values):
    if values.shape[1] == 32 and getattr(dispatcher, '_routed36', False):
        return values
    logical_ids = getattr(dispatcher, '_qwen_logical_experts', None)
    if logical_ids is None:
        indices = dispatcher.local_expert_indices
        return values[:, indices[0] : indices[-1] + 1].contiguous()
    index = dispatcher._qwen_logical_expert_index
    if index is None or index.device != values.device:
        index = torch.tensor(logical_ids, dtype=torch.long, device=values.device)
        dispatcher._qwen_logical_expert_index = index
    return values.index_select(1, index)


def dispatch_with_probs(dispatcher, hidden_states, probs, permute, use_fused):
    dispatcher.hidden_shape_before_permute = hidden_states.shape
    dispatcher.local_map = local_expert_columns(dispatcher, dispatcher.routing_map)
    local_probs = local_expert_columns(dispatcher, probs)
    event, counts = dispatcher._count36
    dispatcher._count36 = None
    if event.query():
        _ready36[0] += 1
    else:
        event.synchronize()
        _ready36[1] += 1
    if _ready36[0] + _ready36[1] <= 2:
        assert torch.equal(counts, dispatcher.local_map.sum(dim=0).cpu())

    import qwen_mate_wgrad as mate36

    mate36.publish36(tuple(counts.tolist()), dispatcher._device36)
    dispatcher._device36 = None
    count = counts.sum().item()
    dispatcher.s5000_fused_mapping = use_fused and count > 0
    assert dispatcher.s5000_fused_mapping and hidden_states.shape == (16384, 2048)
    dispatcher.hidden_shape_before_permute = (65536, 2048)
    hidden, local_probs, mapping, dispatcher._idxdual, dispatcher._refmt = Fusion36.apply(
        hidden_states, local_probs, dispatcher.local_map, count, dispatcher.tp_ep_group
    )
    dispatcher.local_probs = local_probs
    dispatcher.reversed_local_input_permutation_mapping = mapping
    dispatcher.routing_map = None
    return hidden, counts, local_probs


def install(*, fused=False):
    from megatron.core.transformer.moe import token_dispatcher

    cls = token_dispatcher.MoEAllGatherTokenDispatcher
    original_dispatch = cls.dispatch_postprocess
    original_combine = cls.combine_preprocess
    reported = False

    def dispatch(self, hidden_states, probs):
        nonlocal reported
        self.s5000_fused_mapping = False
        if self.config.moe_permute_fusion or hidden_states.device.type != 'musa':
            if getattr(self, '_qwen_logical_experts', None) is not None:
                raise RuntimeError('Omni expert placement requires the MUSA AllGather permutation')
            return original_dispatch(self, hidden_states, probs)
        use_fused = (
            fused
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and probs.dtype in (torch.float32, torch.bfloat16)
            and len(self.local_expert_indices) % 4 == 0
            and hidden_states.shape[-1] % 128 == 0
        )
        if not reported and os.environ.get('RANK', '0') == '0':
            print(f'QWEN_PERMUTE_REUSE active: AllGather mask+probability permutation, fused={use_fused}', flush=True)
            reported = True
        return dispatch_with_probs(self, hidden_states, probs, token_dispatcher.permute, use_fused)

    def combine(self, hidden_states):
        if not getattr(self, 's5000_fused_mapping', False):
            return original_combine(self, hidden_states)
        return hidden_states

    import atexit

    hit = [0]
    atexit.register(lambda: print(f'ROUTE36 rank={os.environ["RANK"]} hits={hit[0]}', flush=True))

    def token_dispatch(self, hidden_states, probs):
        group = self.tp_ep_group
        assert self.tp_size == 1 and self.ep_size == 4 and self.routing_map.dtype == torch.bool
        if not hasattr(self, '_order36'):
            assert tuple(self.local_expert_indices) == tuple(range(group.rank() * 32, group.rank() * 32 + 32))
            self._order36 = torch.tensor(self._physical36, device=probs.device, dtype=torch.int32)
            self._inverse36 = torch.tensor(self._logical36, device=probs.device, dtype=torch.int32)
        probs, self.routing_map = Route36.apply(probs, self.routing_map, self._order36, self._inverse36, group)
        assert getattr(self, '_count36', None) is None
        host = torch.empty(32, dtype=torch.int64, pin_memory=True)
        rows36 = self.routing_map.sum(dim=0)
        self._device36 = rows36.int()
        host.copy_(rows36, non_blocking=True)
        done = torch.musa.Event()
        done.record()
        self._count36 = done, host
        self._routed36 = True
        hit[0] += 1
        assert hidden_states.dtype == torch.bfloat16
        return hidden_states, probs

    def token_combine(self, hidden_states):
        assert hidden_states.dtype == self.local_probs.dtype == torch.bfloat16
        i = self._idxdual
        self._idxdual = None
        ref = self._refmt
        self._refmt = None
        return Dual36.apply(hidden_states, self.reversed_local_input_permutation_mapping, i, self.tp_ep_group, ref)

    cls.token_combine = token_combine
    cls.token_dispatch = token_dispatch
    cls.dispatch_postprocess = dispatch
    cls.combine_preprocess = combine


import torch, triton, triton.language as tl
import torch.distributed as dist


@triton.jit
def _pack(p, m, o, d, N: tl.constexpr):
    t = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    slot = t // (N * 32) * 32 + t % 32
    src = t // 32 % N * 128 + tl.load(o + slot).to(tl.int32)
    tl.store(d + t // (N * 32) * (N * 64) + t % (N * 32), tl.load(p + src))
    tl.store(d + t // (N * 32) * (N * 64) + t % (N * 32) + N * 32, tl.load(m + src).to(tl.float32))


@triton.jit
def _unpack(d, p, m, N: tl.constexpr):
    t = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    src = t // (N * 32) * (N * 64) + t % (N * 32)
    tl.store(p + t, tl.load(d + src))
    tl.store(m + t, tl.load(d + src + N * 32) != 0)


@triton.jit
def _back(d, inv, out, N: tl.constexpr):
    t = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    slot = tl.load(inv + t % 128).to(tl.int32)
    tl.store(out + t, tl.load(d + slot // 32 * (N * 32) + t // 128 * 32 + slot % 32))


class Route36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, probs, mask, order, inverse, group):
        n = probs.size(0)
        assert n % 32 == 0 and mask.shape == probs.shape == (n, 128)
        ctx.group, ctx.inverse, ctx.n = group, inverse, n
        send = probs.new_empty((4, n * 64))
        recv = torch.empty_like(send)
        _pack[(n // 8,)](probs.contiguous(), mask.contiguous(), order, send, n)
        dist.all_to_all_single(recv, send, group=group)
        p = probs.new_empty((4 * n, 32))
        m = mask.new_empty((4 * n, 32))
        _unpack[(n // 8,)](recv, p, m, n)
        return p, m

    @staticmethod
    def backward(ctx, grad, _):
        recv = torch.empty_like(grad, memory_format=torch.contiguous_format)
        dist.all_to_all_single(recv, grad.contiguous(), group=ctx.group)
        result = grad.new_empty((ctx.n, 128))
        _back[(ctx.n // 8,)](recv, ctx.inverse, result, ctx.n)
        return result, None, None, None, None


import atexit

_side36 = None
_ready36 = [0, 0]
atexit.register(
    lambda: print(f'COUNT36 rank={os.environ.get("RANK")} ready={_ready36[0]} waited={_ready36[1]}', flush=True)
)

import triton, triton.language as tl
import torch, torch.distributed as dist


@triton.jit
def _encode36(X, Y, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    row = pid // (CHUNK // R)
    out = row * (B + 4) * CHUNK
    within = pid % (CHUNK // R)
    vals = tl.load(X + pid * 2048 + tl.arange(0, 2048)).to(tl.float32)
    v = tl.reshape(vals, (R, B))
    scale = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30) / 127.0
    q = tl.minimum(127.0, tl.maximum(-127.0, v * (1.0 / scale[:, None]) + tl.where(v >= 0, 0.5, -0.5))).to(tl.int8)
    tl.store(Y + out + within * 2048 + tl.arange(0, 2048), tl.reshape(q, (2048,)))
    tl.store(Y.to(tl.pointer_type(tl.float32)) + out // 4 + CHUNK * B // 4 + within * R + tl.arange(0, R), scale)


@triton.jit
def _decode36(Y, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    row = pid // (CHUNK // R)
    out = row * (B + 4) * CHUNK
    within = pid % (CHUNK // R)
    q = tl.load(Y + out + within * 2048 + tl.arange(0, 2048)).to(tl.float32)
    scale = tl.load(Y.to(tl.pointer_type(tl.float32)) + out // 4 + CHUNK * B // 4 + within * R + tl.arange(0, R))
    tl.store(X + pid * 2048 + tl.arange(0, 2048), tl.reshape(tl.reshape(q, (R, B)) * scale[:, None], (2048,)))


@triton.jit
def _sum36(Y, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    idx = tl.arange(0, 2048)
    acc = tl.full([R, B], 0, tl.float32)
    for j in tl.static_range(4):
        out = j * (B + 4) * CHUNK
        q = tl.load(Y + out + pid * 2048 + idx).to(tl.float32)
        scale = tl.load(Y.to(tl.pointer_type(tl.float32)) + out // 4 + CHUNK * B // 4 + pid * R + tl.arange(0, R))
        acc += tl.reshape(q, (R, B)) * scale[:, None]
    tl.store(X + pid * 2048 + idx, tl.reshape(acc, (2048,)))


def pack36(x, b, parts):
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.numel() % (b * parts) == 0
    n = x.numel() // b
    y = x.new_empty(n * (b + 4), dtype=torch.int8)
    _encode36[(n * b // 2048,)](x, y, b, n // parts, num_warps=4)
    return y


def qag36(x, g, b):
    y = pack36(x, b, 1)
    v = y.new_empty(y.numel() * 4)
    dist.all_gather_into_tensor(v, y, group=g)
    result = x.new_empty((4 * x.shape[0], x.shape[1]))
    n = x.numel() // b
    _decode36[(4 * n * b // 2048,)](v, result, b, n, num_warps=4)
    return result


def qrs36(x, g, b):
    y = pack36(x, b, 4)
    v = torch.empty_like(y)
    dist.all_to_all_single(v, y, group=g)
    result = x.new_empty((x.shape[0] // 4, x.shape[1]))
    n = result.numel() // b
    _sum36[(n * b // 2048,)](v, result, b, n, num_warps=4)
    return result


_qhits = [0] * 4
atexit.register(lambda: print(f'QCOMM36 rank={os.environ.get("RANK")} hits={_qhits}', flush=True))


def _measuredq(x, g, i):
    assert g.size() == 4 and x.shape == ((16384, 2048) if i in (0, 3) else (65536, 2048))
    x = x.contiguous()
    ag = i in (0, 3)
    if i in (1, 3):
        y = qag46(x, g, 32) if ag else qrs46(x, g, 32)
        _four36[i] += 1
    else:
        y = qag36(x, g, 128) if ag else qrs36(x, g, 128)
    if not _qhits[i]:
        ref = torch.empty_like(y)
        (dist.all_gather_into_tensor if ag else dist.reduce_scatter_tensor)(ref, x, group=g)
        # sample one row per 16 to keep transient footprint small
        z = ref[::16].float()
        err = (y[::16].float() - z).norm() / z.norm().clamp_min(1e-30)
        print(f'QDIFF36 rank={os.environ["RANK"]} op={i} rel={err.item()}', flush=True)
    _qhits[i] += 1
    return y


class _QDispatch36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g):
        ctx.g = g
        return _measuredq(x, g, 0)

    @staticmethod
    def backward(ctx, dy):
        return _measuredq(dy, ctx.g, 1), None


class _QCombine36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g):
        ctx.g = g
        return _measuredq(x, g, 2)

    @staticmethod
    def backward(ctx, dy):
        return _measuredq(dy, ctx.g, 3), None


@triton.jit
def _encode46(X, Y, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    row = pid // (CHUNK // R)
    out = row * (B // 2 + 2) * CHUNK
    within = pid % (CHUNK // R)
    vals = tl.load(X + pid * 2048 + tl.arange(0, 2048)).to(tl.float32)
    v = tl.reshape(vals, (R, B))
    scale = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30) / 7.0
    q = tl.minimum(7.0, tl.maximum(-7.0, v * (1.0 / scale[:, None]) + tl.where(v >= 0, 0.5, -0.5))).to(tl.int8)
    lo, hi = tl.split(tl.reshape(q, (1024, 2)))
    tl.store(
        Y + out + within * 1024 + tl.arange(0, 1024), ((lo.to(tl.int32) & 15) | (hi.to(tl.int32) << 4)).to(tl.int8)
    )
    tl.store(Y.to(tl.pointer_type(tl.bfloat16)) + out // 2 + CHUNK * B // 4 + within * R + tl.arange(0, R), scale)


@triton.jit
def _decode46(Y, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    row = pid // (CHUNK // R)
    out = row * (B // 2 + 2) * CHUNK
    within = pid % (CHUNK // R)
    z = tl.load(Y + out + within * 1024 + tl.arange(0, 1024)).to(tl.int32)
    q = tl.reshape(tl.join(((z & 15) ^ 8) - 8, z >> 4), (2048,)).to(tl.float32)
    scale = tl.load(Y.to(tl.pointer_type(tl.bfloat16)) + out // 2 + CHUNK * B // 4 + within * R + tl.arange(0, R))
    tl.store(X + pid * 2048 + tl.arange(0, 2048), tl.reshape(tl.reshape(q, (R, B)) * scale[:, None], (2048,)))


@triton.jit
def _sum46(Y, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    idx = tl.arange(0, 2048)
    acc = tl.full([R, B], 0, tl.float32)
    for j in tl.static_range(4):
        out = j * (B // 2 + 2) * CHUNK
        z = tl.load(Y + out + pid * 1024 + tl.arange(0, 1024)).to(tl.int32)
        q = tl.reshape(tl.join(((z & 15) ^ 8) - 8, z >> 4), (2048,)).to(tl.float32)
        scale = tl.load(Y.to(tl.pointer_type(tl.bfloat16)) + out // 2 + CHUNK * B // 4 + pid * R + tl.arange(0, R))
        acc += tl.reshape(q, (R, B)) * scale[:, None]
    tl.store(X + pid * 2048 + idx, tl.reshape(acc, (2048,)))


def pack46(x, b, parts):
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.numel() % (b * parts) == 0
    n = x.numel() // b
    y = x.new_empty(n * (b // 2 + 2), dtype=torch.int8)
    _encode46[(n * b // 2048,)](x, y, b, n // parts, num_warps=4)
    return y


def qag46(x, g, b):
    y = pack46(x, b, 1)
    v = y.new_empty(y.numel() * 4)
    dist.all_gather_into_tensor(v, y, group=g)
    result = x.new_empty((4 * x.shape[0], x.shape[1]))
    n = x.numel() // b
    _decode46[(4 * n * b // 2048,)](v, result, b, n, num_warps=4)
    return result


def qrs46(x, g, b):
    y = pack46(x, b, 4)
    v = torch.empty_like(y)
    dist.all_to_all_single(v, y, group=g)
    result = x.new_empty((x.shape[0] // 4, x.shape[1]))
    n = result.numel() // b
    _sum46[(n * b // 2048,)](v, result, b, n, num_warps=4)
    return result


_four36 = [0] * 4
atexit.register(lambda: print(f'GRAD4 rank={os.environ["RANK"]} hits={_four36}', flush=True))


@triton.jit
def _inverse36(M, P, I, O):
    t = tl.program_id(0) * 512 + tl.arange(0, 512)
    d = tl.load(M + t).to(tl.int32)
    tl.store(I + d, t // 32, d >= 0)
    tl.store(O + d, tl.load(P + t), d >= 0)


@triton.jit
def _directdecode36(Y, I, X, B: tl.constexpr):
    R: tl.constexpr = 2048 // B
    dest = tl.program_id(0)
    src = tl.load(I + dest)
    row = src // 16384
    within = src % 16384
    out = row * (B + 4) * 16384 * R
    idx = tl.arange(0, 2048)
    v = tl.load(Y + out + within * 2048 + idx).to(tl.float32)
    scale = tl.load(Y.to(tl.pointer_type(tl.float32)) + out // 4 + 8388608 + within * R + tl.arange(0, R))
    tl.store(X + dest * 2048 + idx, tl.reshape(tl.reshape(v, (R, B)) * scale[:, None], (2048,)))


def fused36(y, m, p, n, nw):
    i = p.new_empty(n, dtype=torch.int32)
    o = p.new_empty(n)
    x = y.new_empty((n, 2048), dtype=torch.bfloat16)
    _inverse36[(4096,)](m, p, i, o)
    _directdecode36[(n,)](y, i, x, 128, num_warps=nw)
    return x, o, i


_fh = [0, 0]
atexit.register(lambda: print(f'FUSED36 rank={os.environ["RANK"]} hits={_fh}', flush=True))


class Fusion36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, mask, n, g):
        from qwen_te_permutation_prefix import make_row_id_map_prefix
        from transformer_engine.pytorch import permutation as te

        assert p.shape == mask.shape == (65536, 32) and p.is_contiguous() and mask.is_contiguous()
        ctx.g = g
        z = pack36(x, 128, 1)
        y = z.new_empty(z.numel() * 4)
        transfer = dist.all_gather_into_tensor(y, z, group=g, async_op=True)
        mt, o, i = joinrows36(mask, p, n)
        c = tight(mt)
        transfer.wait()
        h = y.new_empty((n, 2048), dtype=torch.bfloat16)
        _directdecode36[(n,)](y, i, h, 128, num_warps=8)
        if _fh[0] < (18 if int(os.environ['RANK']) < 8 else 30):
            original, m = make_row_id_map_prefix(mask, 65536, 32)
            ir = torch.empty_like(i)
            pr = torch.empty_like(o)
            _inverse36[(4096,)](m, p, ir, pr)
            assert torch.equal(original, mt) and torch.equal(i, ir) and torch.equal(o, pr)
            _jh[1] += 1
        if not _fh[0]:
            a = _measuredq(x, g, 0)
            u, v = te.tex.moe_permute_mask(te.TE_DType[a.dtype], a, m, p, 65536, 32, n, 2048)
            assert torch.equal(h, u) and torch.equal(o, v)
            te.use_musa_kernel = True
        else:
            _qhits[0] += 1

        audit = _fh[0] < (18 if int(os.environ['RANK']) < 8 else 30)
        ctx.save_for_backward(c, mt if audit else None)
        ctx.mark_non_differentiable(c, i, mt)
        _fh[0] += 1
        return h, o, c, i, mt if audit else mt.new_empty(0)

    @staticmethod
    def backward(ctx, dy, dp, _, _idx, _mt):
        from transformer_engine.pytorch.permutation import tex, TE_DType

        c, mt = ctx.saved_tensors
        assert dy.is_contiguous() and dp.is_contiguous() and dp.dtype == dy.dtype == torch.bfloat16
        prob = dp.new_zeros((65536, 32))
        y = dy.new_empty(75497472, dtype=torch.int8)
        _bpack36[(65536,)](dy, c, dp, prob, y, num_warps=4)
        if mt is not None:
            dx, ref = tex.moe_unpermute_mask(
                TE_DType[dy.dtype], dy, mt, torch.empty(0), dp, 65536, 32, 2048, torch.empty(0)
            )
            assert torch.equal(prob, ref), ('prob', prob.shape, ref.shape)
            assert torch.equal(y, pack46(dx, 32, 4)), 'packet'
            _bh[1] += 1
        v = torch.empty_like(y)
        dist.all_to_all_single(v, y, group=ctx.g)
        result = dy.new_empty((16384, 2048))
        _sum46[(16384,)](v, result, 32, 1048576, num_warps=4)
        if mt is not None:
            if not _bh[0]:
                prior = qrsold46(dx, ctx.g, 32)
                target = prior.float()
                diff = (result.float() - target).norm() / target.norm().clamp_min(1e-30)
                print(f'SCALE36 rank={os.environ["RANK"]} op=1 rel={diff.item()}', flush=True)
                del target, prior
            assert torch.equal(result, _measuredq(dx, ctx.g, 1))
        else:
            _qhits[1] += 1
            _four36[1] += 1
        _fh[1] += 1
        _bh[0] += 1
        return result, prob, None, None, None


@triton.jit
def _jump46(Y, I, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    dst = tl.program_id(0)
    pid = tl.load(I + dst)
    row = pid // (CHUNK // R)
    out = row * (B // 2 + 2) * CHUNK
    within = pid % (CHUNK // R)
    z = tl.load(Y + out + within * 1024 + tl.arange(0, 1024)).to(tl.int32)
    q = tl.reshape(tl.join(((z & 15) ^ 8) - 8, z >> 4), (2048,)).to(tl.float32)
    scale = tl.load(Y.to(tl.pointer_type(tl.bfloat16)) + out // 2 + CHUNK * B // 4 + within * R + tl.arange(0, R))
    tl.store(X + dst * 2048 + tl.arange(0, 2048), tl.reshape(tl.reshape(q, (R, B)) * scale[:, None], (2048,)))


_dh = [0, 0, 0]
atexit.register(lambda: print(f'DUAL36 rank={os.environ["RANK"]} hits={_dh}', flush=True))


class Dual36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, i, g, mt):
        from transformer_engine.pytorch.permutation import tex, TE_DType

        assert x.shape == (i.numel(), 2048) and x.is_contiguous() and c.shape == (65536, 9)
        ctx.save_for_backward(i)
        ctx.g = g
        y = gpack(x, c, 2048, 4, False)
        if not _dh[0]:
            u, _ = tex.moe_unpermute_mask(
                TE_DType[x.dtype], x, mt, torch.empty(0), torch.empty(0), 65536, 32, 2048, torch.empty(0)
            )
            assert torch.equal(y, pack36(u, 128, 4))
            _gh[1] += 1
        v = torch.empty_like(y)
        dist.all_to_all_single(v, y, group=g)
        result = x.new_empty((16384, 2048))
        _sum36[(16384,)](v, result, 128, 262144, num_warps=8)
        if not _dh[0]:
            assert torch.equal(result, _measuredq(u, g, 2))
        else:
            _qhits[2] += 1
        _dh[0] += 1
        _gh[0] += 1
        return result

    @staticmethod
    def backward(ctx, dy):
        (i,) = ctx.saved_tensors
        assert dy.shape == (16384, 2048) and dy.dtype == torch.bfloat16
        z = pack46(dy.contiguous(), 32, 1)
        y = z.new_empty(z.numel() * 4)
        dist.all_gather_into_tensor(y, z, group=ctx.g)
        dx = dy.new_empty((i.numel(), 2048))
        _jump46[(i.numel(),)](y, i, dx, 32, 1048576, num_warps=8)
        if not _dh[1]:
            check = torch.empty_like(dx)
            _jump46[(i.numel(),)](y, i, check, 32, 1048576, num_warps=4)
            assert torch.equal(check, dx)
            del check
            print(f'JUMP46 rank={os.environ["RANK"]} equal rows={i.numel()}', flush=True)
            prior = qagold46(dy.contiguous(), ctx.g, 32)
            src = i[::32].long()
            target = prior.index_select(0, src).float()
            diff = (dx[::32].float() - target).norm() / target.norm().clamp_min(1e-30)
            print(f'SCALE36 rank={os.environ["RANK"]} op=3 rel={diff.item()}', flush=True)
            del prior, target
        if not _dh[1]:
            ref = _measuredq(dy, ctx.g, 3)
            for k in range(0, i.numel(), 8192):
                assert torch.equal(dx[k : k + 8192], ref.index_select(0, i[k : k + 8192].long()))
            _dh[2] += 1
        else:
            _four36[3] += 1
            _qhits[3] += 1
        _dh[1] += 1
        return dx, None, None, None, None


_jh = [0, 0]
atexit.register(lambda: print(f'JOIN36 rank={os.environ["RANK"]} hits={_jh}', flush=True))


@triton.jit
def _join36(M, T, P, I, O):
    bid = tl.program_id(0)
    row = (bid % 256) * 256 + tl.arange(0, 256)
    e = bid // 256
    off = bid * 256 + tl.arange(0, 256)
    local = tl.load(M + off).to(tl.int32)
    prev = tl.load(T + bid - 1, mask=bid > 0, other=0).to(tl.int32)
    dst = prev + local - 1
    valid = local > 0
    tl.store(M + off, tl.where(valid, dst, -1))
    tl.store(I + dst, row, valid)
    tl.store(O + dst, tl.load(P + row * 32 + e, mask=valid, other=0.0), valid)


def joinrows36(mask, p, n):
    from transformer_engine.pytorch.triton.permutation import _row_id_map_pass_1_kernel_musa

    mt = p.new_empty((32, 65536), dtype=torch.int64)
    t = mt.new_empty((32, 256))
    _row_id_map_pass_1_kernel_musa[(32, 256)](mask, mt, t, 65536, 32, 1, 256)
    pre = t.view(-1).cumsum(0)
    i = p.new_empty(n, dtype=torch.int32)
    o = p.new_empty(n)
    _join36[(8192,)](mt, pre, p, i, o, num_warps=2)
    _jh[0] += 1
    return mt, o, i


@triton.jit
def _tight36(M, C):
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    e = tl.arange(0, 32)
    v = tl.load(M + e[:, None] * 65536 + r[None, :]).to(tl.int32)
    ok = (v >= 0).to(tl.int32)
    pos = tl.cumsum(ok, axis=0) - 1
    tl.store(C + r[None, :] * 9 + pos, v | (e[:, None] << 20), ok > 0)
    tl.store(C + r * 9 + 8, tl.sum(ok, 0))


@triton.jit
def _gpack36(X, C, Y, K: tl.constexpr, CAST: tl.constexpr):
    pid = tl.program_id(0) // (2048 // K)
    piece = tl.program_id(0) % (2048 // K)
    idx = tl.arange(0, K)
    size = tl.load(C + pid * 9 + 8)
    acc = tl.full([K], 0, tl.float32)
    for j in range(0, size):
        src = tl.load(C + pid * 9 + j) & 1048575
        acc += tl.load(X + src * 2048 + piece * K + idx).to(tl.float32)
        if CAST:
            acc = acc.to(tl.bfloat16).to(tl.float32)
    v = tl.reshape(acc.to(tl.bfloat16).to(tl.float32), (K // 128, 128))
    scale = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30) / 127.0
    q = tl.minimum(127.0, tl.maximum(-127.0, v * (1.0 / scale[:, None]) + tl.where(v >= 0, 0.5, -0.5))).to(tl.int8)
    out = (pid // 16384) * 34603008
    row = pid % 16384
    tl.store(Y + out + row * 2048 + piece * K + idx, tl.reshape(q, (K,)))
    tl.store(
        Y.to(tl.pointer_type(tl.float32))
        + out // 4
        + 8388608
        + row * 16
        + piece * (K // 128)
        + tl.arange(0, K // 128),
        scale,
    )


def tight(mt):
    c = mt.new_empty((65536, 9), dtype=torch.int32)
    _tight36[(1024,)](mt, c, num_warps=4)
    return c


def gpack(x, c, k, nw, cast):
    y = x.new_empty(138412032, dtype=torch.int8)
    _gpack36[(65536 * (2048 // k),)](x, c, y, k, cast, num_warps=nw)
    return y


_gh = [0, 0]
atexit.register(lambda: print(f'GPACK36 rank={os.environ["RANK"]} hits={_gh}', flush=True))

_bh = [0, 0]
atexit.register(lambda: print(f'BPACK36 rank={os.environ["RANK"]} hits={_bh}', flush=True))


@triton.jit
def _bpack36(X, C, D, P, Y):
    pid = tl.program_id(0)
    idx = tl.arange(0, 2048)
    size = tl.load(C + pid * 9 + 8)
    acc = tl.full([2048], 0, tl.float32)
    for j in range(0, size):
        pair = tl.load(C + pid * 9 + j)
        src = pair & 1048575
        tl.store(P + pid * 32 + (pair >> 20), tl.load(D + src))
        acc += tl.load(X + src * 2048 + idx).to(tl.float32)
    v = tl.reshape(acc.to(tl.bfloat16).to(tl.float32), (64, 32))
    out = pid // 16384 * 18874368
    within = pid % 16384
    B: tl.constexpr = 32
    R: tl.constexpr = 64
    CHUNK: tl.constexpr = 1048576
    scale = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30) / 7.0
    q = tl.minimum(7.0, tl.maximum(-7.0, v * (1.0 / scale[:, None]) + tl.where(v >= 0, 0.5, -0.5))).to(tl.int8)
    lo, hi = tl.split(tl.reshape(q, (1024, 2)))
    tl.store(
        Y + out + within * 1024 + tl.arange(0, 1024), ((lo.to(tl.int32) & 15) | (hi.to(tl.int32) << 4)).to(tl.int8)
    )
    tl.store(Y.to(tl.pointer_type(tl.bfloat16)) + out // 2 + CHUNK * B // 4 + within * R + tl.arange(0, R), scale)


@triton.jit
def _encodeold46(X, Y, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    row = pid // (CHUNK // R)
    out = row * (B // 2 + 4) * CHUNK
    within = pid % (CHUNK // R)
    vals = tl.load(X + pid * 2048 + tl.arange(0, 2048)).to(tl.float32)
    v = tl.reshape(vals, (R, B))
    scale = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30) / 7.0
    q = tl.minimum(7.0, tl.maximum(-7.0, v * (1.0 / scale[:, None]) + tl.where(v >= 0, 0.5, -0.5))).to(tl.int8)
    lo, hi = tl.split(tl.reshape(q, (1024, 2)))
    tl.store(
        Y + out + within * 1024 + tl.arange(0, 1024), ((lo.to(tl.int32) & 15) | (hi.to(tl.int32) << 4)).to(tl.int8)
    )
    tl.store(Y.to(tl.pointer_type(tl.float32)) + out // 4 + CHUNK * B // 8 + within * R + tl.arange(0, R), scale)


@triton.jit
def _decodeold46(Y, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    row = pid // (CHUNK // R)
    out = row * (B // 2 + 4) * CHUNK
    within = pid % (CHUNK // R)
    z = tl.load(Y + out + within * 1024 + tl.arange(0, 1024)).to(tl.int32)
    q = tl.reshape(tl.join(((z & 15) ^ 8) - 8, z >> 4), (2048,)).to(tl.float32)
    scale = tl.load(Y.to(tl.pointer_type(tl.float32)) + out // 4 + CHUNK * B // 8 + within * R + tl.arange(0, R))
    tl.store(X + pid * 2048 + tl.arange(0, 2048), tl.reshape(tl.reshape(q, (R, B)) * scale[:, None], (2048,)))


@triton.jit
def _sumold46(Y, X, B: tl.constexpr, CHUNK: tl.constexpr):
    R: tl.constexpr = 2048 // B
    pid = tl.program_id(0)
    idx = tl.arange(0, 2048)
    acc = tl.full([R, B], 0, tl.float32)
    for j in tl.static_range(4):
        out = j * (B // 2 + 4) * CHUNK
        z = tl.load(Y + out + pid * 1024 + tl.arange(0, 1024)).to(tl.int32)
        q = tl.reshape(tl.join(((z & 15) ^ 8) - 8, z >> 4), (2048,)).to(tl.float32)
        scale = tl.load(Y.to(tl.pointer_type(tl.float32)) + out // 4 + CHUNK * B // 8 + pid * R + tl.arange(0, R))
        acc += tl.reshape(q, (R, B)) * scale[:, None]
    tl.store(X + pid * 2048 + idx, tl.reshape(acc, (2048,)))


def packold46(x, b, parts):
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.numel() % (b * parts) == 0
    n = x.numel() // b
    y = x.new_empty(n * (b // 2 + 4), dtype=torch.int8)
    _encodeold46[(n * b // 2048,)](x, y, b, n // parts, num_warps=4)
    return y


def qagold46(x, g, b):
    y = packold46(x, b, 1)
    v = y.new_empty(y.numel() * 4)
    dist.all_gather_into_tensor(v, y, group=g)
    result = x.new_empty((4 * x.shape[0], x.shape[1]))
    n = x.numel() // b
    _decodeold46[(4 * n * b // 2048,)](v, result, b, n, num_warps=4)
    return result


def qrsold46(x, g, b):
    y = packold46(x, b, 4)
    v = torch.empty_like(y)
    dist.all_to_all_single(v, y, group=g)
    result = x.new_empty((x.shape[0] // 4, x.shape[1]))
    n = result.numel() // b
    _sumold46[(n * b // 2048,)](v, result, b, n, num_warps=4)
    return result
