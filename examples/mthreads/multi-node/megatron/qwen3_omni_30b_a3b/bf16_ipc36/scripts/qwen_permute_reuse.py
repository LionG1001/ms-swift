"""BF16 MoE transport for PP2, EP4 and two expert replicas per node.

Each source sends even rows to ranks 0..3 and odd rows to ranks 4..7.
Every rank still sees 8 * 8192 rows. The reverse exchange restores token
order and applies the BF16 addition order of the original EP4 communicator.
The activation and route gradients meet at Join75 before RMSNorm backward.
"""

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
    assert (
        hidden_states.dtype == torch.bfloat16
        and hidden_states.shape == (16384, 2048)
        and hidden_states.is_contiguous()
    )
    global _ipc129
    if _ipc129 is None:
        _ipc129 = IPC129(hidden_states)
    _ipc129.publish(hidden_states)
    keep = _fh[0] % 18 < 10 if int(os.environ['RANK']) < 8 else _fh[0] % 30 < 5
    gathered = hidden_states.new_empty((65536, 2048)) if keep else hidden_states
    transfer = keep
    _early52[0] += 1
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
        hidden_states,
        local_probs,
        dispatcher.local_map,
        count,
        dispatcher.tp_ep_group,
        (gathered, transfer, dispatcher._state75),
    )
    dispatcher._state75 = None
    dispatcher.local_probs = local_probs
    dispatcher.reversed_local_input_permutation_mapping = mapping
    dispatcher.routing_map = None
    return hidden, counts, local_probs


def install(*, fused=False):
    from megatron.core.transformer.moe import token_dispatcher

    install75()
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
        probs, self.routing_map = Route36.apply(
            probs, self.routing_map, self._order36, self._inverse36, dp125(), self._state75
        )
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
    slot = t // (N * 32) % 4 * 32 + t % 32
    src = (t // 32 % N * 2 + t // (N * 128)) * 128 + tl.load(o + slot).to(tl.int32)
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
    tl.store(out + t, tl.load(d + (t // 128 % 2 * 4 + slot // 32) * (N * 32) + t // 256 * 32 + slot % 32))


class Route36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, probs, mask, order, inverse, group, state):
        ctx.state75 = state
        n = probs.size(0)
        assert n % 32 == 0 and mask.shape == probs.shape == (n, 128)
        ctx.group, ctx.inverse, ctx.n = group, inverse, n
        assert n == 16384 and group.size() == 8
        send = probs.new_empty((8, n * 32))
        recv = torch.empty_like(send)
        _pack[(n // 8,)](probs.contiguous(), mask.contiguous(), order, send, n // 2)
        dist.all_to_all_single(recv, send, group=group)
        p = probs.new_empty((4 * n, 32))
        m = mask.new_empty((4 * n, 32))
        _unpack[(n // 8,)](recv, p, m, n // 2)
        if not _hit125[0]:
            ref = probs.new_empty((8 * n, 128))
            dist.all_gather_into_tensor(ref, probs.contiguous(), group=group)
            ids = order.view(4, 32)[group.rank() % 4].long()
            expected = ref.view(8, n, 128)[:, group.rank() // 4 :: 2].reshape(-1, 128).index_select(1, ids)
            assert torch.equal(p, expected)
            _hit125[0] += 1
        return p, m

    @staticmethod
    def backward(ctx, grad, _):
        w, recv, source, ref = ctx.state75.pop('a2a')
        w.wait()
        assert source.data_ptr() == grad.data_ptr()
        if ref is not None:
            assert torch.equal(ref.view(torch.int16), recv.view(torch.int16))
            _sync75[4] += 1
        result = grad.new_empty((ctx.n, 128))
        _back[(ctx.n // 8,)](recv, ctx.inverse, result, ctx.n // 2)
        if ref is not None:
            expected = (
                recv.view(2, 4, ctx.n // 2, 32)
                .permute(2, 0, 1, 3)
                .reshape(ctx.n, 128)
                .index_select(1, ctx.inverse.long())
            )
            assert torch.equal(result, expected)
            print(f'INTER127 rank={dist.get_rank()} rows={ctx.n}', flush=True)
        return result, None, None, None, None, None


import atexit

_ready36 = [0, 0]
atexit.register(
    lambda: print(f'COUNT36 rank={os.environ.get("RANK")} ready={_ready36[0]} waited={_ready36[1]}', flush=True)
)

import triton, triton.language as tl
import torch, torch.distributed as dist


@triton.jit
def _inverse36(M, P, I, O):
    t = tl.program_id(0) * 512 + tl.arange(0, 512)
    d = tl.load(M + t).to(tl.int32)
    tl.store(I + d, t // 32, d >= 0)
    tl.store(O + d, tl.load(P + t), d >= 0)


_fh = [0, 0]
atexit.register(lambda: print(f'FUSED36 rank={os.environ["RANK"]} hits={_fh}', flush=True))


class Fusion36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, mask, n, g, pending):
        from qwen_te_permutation_prefix import make_row_id_map_prefix
        from transformer_engine.pytorch import permutation as te

        assert p.shape == mask.shape == (65536, 32) and p.is_contiguous() and mask.is_contiguous()
        ctx.g = g
        assert x.dtype == torch.bfloat16 and x.shape == (16384, 2048) and x.is_contiguous()
        y, transfer, ctx.state75 = pending
        mt, o, i = joinrows36(mask, p, n)
        c = tight(mt)
        h = y.new_empty((n, 2048), dtype=torch.bfloat16)
        _ipc129.read(c, h, y, transfer)
        if _fh[0] < (18 if int(os.environ['RANK']) < 8 else 30):
            ref = x.new_empty(65536, 2048)
            w, b = fan125(x, ref)
            w.wait()
            assert torch.equal(h, ref.index_select(0, i.long()))
            if transfer:
                assert torch.equal(y, ref)
            del ref, w, b
            _stat129[3] += 1
        _early52[1] += 1
        if not _fh[0]:
            check125(x, y)
            _early52[2] += 1
        _share65[0] += 1
        _hit125[1] += 1
        _native48[0] += 1
        if _fh[0] < (18 if int(os.environ['RANK']) < 8 else 30):
            original, m = make_row_id_map_prefix(mask, 65536, 32)
            ir = torch.empty_like(i)
            pr = torch.empty_like(o)
            _inverse36[(4096,)](m, p, ir, pr)
            assert torch.equal(original, mt) and torch.equal(i, ir) and torch.equal(o, pr)
            _jh[1] += 1
        if not _fh[0]:
            u, v = te.tex.moe_permute_mask(te.TE_DType[y.dtype], y, m, p, 65536, 32, n, 2048)
            assert torch.equal(h, u) and torch.equal(o, v)
            te.use_musa_kernel = True
            _native48[4] += 1
        audit = _fh[0] < (18 if int(os.environ['RANK']) < 8 else 30)
        ctx.save_for_backward(c, mt if audit else None)
        ctx.mark_non_differentiable(c, i, mt)
        _fh[0] += 1
        if (_fh[0] - 1) % 18 < 10 if int(os.environ['RANK']) < 8 else (_fh[0] - 1) % 30 < 5:
            import qwen_mate_wgrad as mate90

            assert not mate90._link90 and y.is_contiguous() and y.numel() == 65536 * 2048
            mate90._link90.append((y, c, h.data_ptr(), n))
        return h, o, c, i, mt if audit else mt.new_empty(0)

    @staticmethod
    def backward(ctx, dy, dp, _, _idx, _mt):
        from transformer_engine.pytorch.permutation import tex, TE_DType

        c, mt = ctx.saved_tensors
        assert dy.is_contiguous() and dp.is_contiguous() and dp.dtype == dy.dtype == torch.bfloat16
        prob = dp.new_zeros((65536, 32))
        y = dy.new_empty((65536, 2048))
        _merge48[(65536,)](dy, c, dp, prob, y, True, num_warps=8)
        _share65[2] += 1
        if mt is not None:
            dx, ref = tex.moe_unpermute_mask(
                TE_DType[dy.dtype], dy, mt, torch.empty(0), dp, 65536, 32, 2048, torch.empty(0)
            )
            assert torch.equal(prob, ref) and torch.equal(y, dx)
            del dx, ref
            _bh[1] += 1
        state = ctx.state75
        assert not state
        recv = torch.empty_like(prob)
        buf = torch.empty_like(y)
        g = dp125()
        ref = None
        rr = None
        if not _sync75[1]:
            ref = gold125(y)
            rr = torch.empty_like(prob)
            dist.all_to_all_single(rr, prob, group=g)
        state['a2a'] = (dist.all_to_all_single(recv, prob, group=g, async_op=True), recv, prob, rr)
        state['rs'] = (dist.all_to_all_single(buf, y, group=g, async_op=True), buf, ref, y)
        _hit125[2] += 1
        _sync75[1] += 1
        _native48[1] += 1
        _fh[1] += 1
        _bh[0] += 1
        _early52[3] += 1
        return None, prob, None, None, None, None


_dh = [0, 0, 0]
atexit.register(lambda: print(f'DUAL36 rank={os.environ["RANK"]} hits={_dh}', flush=True))


class Dual36(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, i, g, mt):
        from transformer_engine.pytorch.permutation import tex, TE_DType

        assert x.shape == (i.numel(), 2048) and x.is_contiguous() and c.shape == (65536, 9)
        ctx.save_for_backward(i, c)
        ctx.g = g
        assert x.dtype == torch.bfloat16
        y = x.new_empty((65536, 2048))
        _merge48[(65536,)](x, c, x, x, y, False, num_warps=8)
        _share65[3] += 1
        if not _dh[0]:
            u, _ = tex.moe_unpermute_mask(
                TE_DType[x.dtype], x, mt, torch.empty(0), torch.empty(0), 65536, 32, 2048, torch.empty(0)
            )
            assert torch.equal(y, u)
            del u
            _gh[1] += 1
        result = x.new_empty((16384, 2048))
        buf = torch.empty_like(y)
        global _table128
        if _table128 is None:
            _table128 = calibrate128(g, y)
        ref = gold125(y) if not _dh[0] else None
        dist.all_to_all_single(buf, y, group=dp125())
        fold125(buf, result, ref)
        _hit125[3] += 1
        _native48[2] += 1
        _dh[0] += 1
        _gh[0] += 1
        return result

    @staticmethod
    def backward(ctx, dy):
        i, c = ctx.saved_tensors
        assert dy.shape == (16384, 2048) and dy.dtype == torch.bfloat16
        dy = dy.contiguous()
        _ipc129.publish(dy)
        dx = dy.new_empty((i.numel(), 2048))
        _ipc129.read(c, dx, dy, False)
        _share65[1] += 1
        _hit125[4] += 1
        if _dh[1] < (18 if int(os.environ['RANK']) < 8 else 30):
            y = dy.new_empty(65536, 2048)
            w, b = fan125(dy, y)
            w.wait()
            assert torch.equal(dx, y.index_select(0, i.long()))
            del w, b
            _stat129[3] += 1
        if not _dh[1]:
            check125(dy, y)
            assert torch.equal(dx, y.index_select(0, i.long()))
            _dh[2] += 1
        _native48[3] += 1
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


def tight(mt):
    c = mt.new_empty((65536, 9), dtype=torch.int32)
    _tight36[(1024,)](mt, c, num_warps=4)
    return c


_gh = [0, 0]
atexit.register(lambda: print(f'GPACK36 rank={os.environ["RANK"]} hits={_gh}', flush=True))

_bh = [0, 0]
atexit.register(lambda: print(f'BPACK36 rank={os.environ["RANK"]} hits={_bh}', flush=True))


_native48 = [0] * 5
atexit.register(lambda: print(f'BF48 rank={os.environ["RANK"]} hits={_native48}', flush=True))


@triton.jit
def _merge48(X, C, D, P, Y, BACK: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.arange(0, 2048)
    size = tl.load(C + pid * 9 + 8)
    acc = tl.full([2048], 0, tl.float32)
    for j in range(0, size):
        pair = tl.load(C + pid * 9 + j)
        src = pair & 1048575
        if BACK:
            tl.store(P + pid * 32 + (pair >> 20), tl.load(D + src))
        acc += tl.load(X + src * 2048 + idx).to(tl.float32)
    tl.store(Y + pid * 2048 + idx, acc)


_early52 = [0] * 4
atexit.register(lambda: print(f'EARLY52 rank={os.environ["RANK"]} hits={_early52}', flush=True))


@triton.jit
def push65(Y, C, X, B: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // (2048 // B)
    j = pid % (2048 // B) * B + tl.arange(0, B)
    n = tl.load(C + r * 9 + 8)
    if n > 0:
        v = tl.load(Y + r * 2048 + j)
        for t in range(n):
            dest = tl.load(C + r * 9 + t) & 1048575
            tl.store(X + dest * 2048 + j, v)


_share65 = [0] * 4
atexit.register(lambda: print(f'SHARE65 rank={os.environ["RANK"]} hits={_share65}', flush=True))


_local67 = [0, 0]
atexit.register(lambda: print(f'LOCAL67 rank={os.environ["RANK"]} hits={_local67}', flush=True))

_sync75 = [0] * 5
atexit.register(lambda: print(f'SYNC75 rank={os.environ["RANK"]} hits={_sync75}', flush=True))


class Join75(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, state):
        ctx.state = state
        return x

    @staticmethod
    def backward(ctx, dr):
        state = ctx.state
        assert list(state) == ['rs'], state.keys()
        work, buf, reference, source = state.pop('rs')
        work.wait()
        dx = buf.new_empty((16384, 2048))
        fold125(buf, dx, reference)
        _hit125[5] += 1
        assert dx.numel() == dr.numel() and dx.dtype == dr.dtype == torch.bfloat16
        import qwen_flash_direct_bwd as bwd77

        assert dr.is_contiguous() and dx.is_contiguous() and not bwd77.pending77
        bwd77.pending77.append((dr, dx, dr._version))
        bwd77.hit77[0] += 1
        total = dr
        if reference is not None:
            assert _hit125[6] == 2
            _sync75[3] += 1
        _sync75[2] += 1
        return total, None


def install75():
    from megatron.core.transformer.moe.moe_layer import MoELayer

    original = MoELayer.route

    def route(self, hidden_states, *args, **kw):
        disp = self.token_dispatcher
        assert getattr(disp, '_state75', None) is None
        state = {}
        disp._state75 = state
        if torch.is_grad_enabled():
            assert hidden_states.requires_grad
            hidden_states = Join75.apply(hidden_states, state)
            _sync75[0] += 1
        return original(self, hidden_states, *args, **kw)

    MoELayer.route = route


@triton.jit
def repeat124(X, T):
    j = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    t = j // 16777216
    off = (j // 2048 % 8192 * 2 + t // 4) * 2048 + j % 2048
    tl.store(T + j, tl.load(X + off))


import torch, torch.distributed as dist, triton, triton.language as tl


@triton.jit
def sum128(X, T, L):
    q = tl.program_id(0)
    j = q * 1024 + tl.arange(0, 1024)
    off = (q // 2 % 2) * 67108864 + q // 4 * 2048 + j % 2048
    code = tl.load(L + q)
    a = tl.load(X + off + (code & 3) * 16777216).to(tl.float32)
    for t in tl.static_range(1, 4):
        b = tl.load(X + off + ((code >> (t * 2)) & 3) * 16777216).to(tl.float32)
        a = (a + b).to(tl.bfloat16).to(tl.float32)
    tl.store(T + j, a)


def calibrate128(g, x):
    # For each possible third operand, send +1024, -1024 and 1, with the
    # destination contributing zero last. BF16 preserves the 1 only when
    # the two large values cancel first. Probe once at the actual RS size.

    r = g.rank()
    assert g.size() == 4 and r == dist.get_rank() % 4
    rows = []
    for dst in range(4):
        others = [i for i in range(4) if i != dst]
        row = []
        for k in range(4):
            z = [i for i in others if i != k]
            row.append(0 if k == dst or r == dst else 1 if r == k else 1024 if r == z[0] else -1024)
        rows.append(row)
    buf = x.new_empty((65536, 2048))
    buf.view(4, -1, 4).copy_(x.new_tensor(rows)[:, None, :])
    y = x.new_empty((16384, 2048))
    dist.reduce_scatter_tensor(y, buf, group=g)
    marks = y.view(-1, 256, 4)
    assert (
        torch.equal(marks, marks[:, :1].expand_as(marks))
        and (marks[:, 0].sum(1) == 1).all()
        and not marks[:, 0, r].any()
    )
    idx = marks[:, 0].float().argmax(1)
    codes = []
    for k in range(4):
        a, b = [i for i in range(4) if i != r and i != k][:2]
        codes.append(a + 4 * b + 16 * k + 64 * r)
    table = torch.tensor(codes, dtype=torch.int32, device=x.device)[idx].contiguous()
    print(f'RING128 rank={dist.get_rank()} counts={idx.bincount(minlength=4).tolist()}', flush=True)
    return table


_table128 = None
from functools import lru_cache


@lru_cache(None)
def dp125():
    # Only the existing node-local DP group spans both expert replicas.

    from megatron.core import parallel_state as ps

    g = ps.get_data_parallel_group()
    r = dist.get_rank()
    peers = list(range(r // 8 * 8, r // 8 * 8 + 8))
    assert dist.get_process_group_ranks(g) == peers and g.rank() == r % 8
    assert dist.get_process_group_ranks(ps.get_expert_data_parallel_group()) == peers[r % 4 :: 4]
    return g


_hit125 = [0] * 7
atexit.register(lambda: print(f'DUAL125 rank={os.environ["RANK"]} hits={_hit125}', flush=True))


def fan125(x, y):
    buf = torch.empty_like(y)
    repeat124[(131072,)](x, buf, num_warps=4)
    return dist.all_to_all_single(y, buf, group=dp125(), async_op=True), buf


def check125(x, y):
    g = dp125()
    ref = torch.empty_like(y)
    # Gather each parity separately as a reference for the all-to-all.
    for h in range(2):
        dist.all_gather_into_tensor(ref, x[h::2].contiguous(), group=g)
        if h == g.rank() // 4:
            assert torch.equal(ref, y)


def gold125(x):
    g = dp125()
    small = x.view(8, 8192, 2048)[:, :16].contiguous()
    ref = x.new_empty(8, 8, 16, 2048)
    dist.all_gather_into_tensor(ref.view(-1), small.view(-1), group=g)
    slices = ref[:, g.rank()].reshape(2, 4, 16, 2048).permute(2, 0, 3, 1).reshape(64, 1024, 4)
    ix = torch.stack([(_table128[:64] >> (2 * k)) & 3 for k in range(4)], 1).long()
    a, b, c, d = slices.gather(2, ix[:, None, :].expand_as(slices)).unbind(-1)
    return (((a + b) + c) + d).view(16, 2, 2048).transpose(0, 1)


def fold125(y, result, ref):
    sum128[(32768,)](y, result, _table128, num_warps=4)
    if ref is not None:
        assert torch.equal(result[:32].view(16, 2, 2048).transpose(0, 1), ref)
        _hit125[6] += 1


@triton.jit
def pull129(P, C, Z, T, R: tl.constexpr, B: tl.constexpr, KEEP: tl.constexpr, STR: tl.constexpr):
    # Rotate source ranks between neighboring programs. Each packed route has
    # eight destinations and a count. Retained layers also need unselected rows.
    pid = tl.program_id(0)
    col = pid % (2048 // B)
    idx = pid // (2048 // B)
    src = (idx // STR + R) % 8
    tok = idx // (STR * 8) * STR + idx % STR
    row = src * 8192 + tok
    j = col * B + tl.arange(0, B)
    k = tl.load(C + row * 9 + 8)
    ptr = tl.load(P + src).to(tl.pointer_type(tl.bfloat16))
    if KEEP or k > 0:
        a = tl.load(tl.multiple_of(ptr, 16) + (tok * 2 + R // 4) * 2048 + j)
        if KEEP:
            tl.store(T + row * 2048 + j, a)
        for t in range(k):
            dest = tl.load(C + row * 9 + t) & 1048575
            tl.store(Z + dest * 2048 + j, a)


import ctypes as C

_P129 = C.c_void_p


class _Handle129(C.Structure):
    _fields_ = [('buf', C.c_byte * 64)]


class IPC129:
    """One 64 MiB BF16 export per local rank, reused on the current stream.

    The first MAX orders publication before peer reads. The second prevents
    a fast producer from overwriting a slot while another GPU is reading.
    Both collectives are required even if this rank has no selected rows.
    """

    def call(self, name, *args):
        rc = getattr(self.lib, 'musa' + name)(*args)
        if rc:
            raise RuntimeError((name, rc))

    def __init__(self, x):
        self.lib = C.CDLL('libmusart.so')
        self.g = dp125()
        self.r = self.g.rank()
        if self.g.size() != 8 or self.r != int(os.environ['LOCAL_RANK']):
            raise RuntimeError('IPC requires node-local DP8 in device order')
        self.buf = _P129()
        self.size = 64 * 1024**2
        self.call('Malloc', C.byref(self.buf), C.c_size_t(self.size))
        h = _Handle129()
        self.call('IpcGetMemHandle', C.byref(h), self.buf)
        handles = [None] * 8
        dist.all_gather_object(handles, bytes(h), group=self.g)
        self.ptr = []
        for j, b in enumerate(handles):
            if self.r == j:
                self.ptr.append(self.buf)
                continue
            p = _P129()
            self.call('IpcOpenMemHandle', C.byref(p), _Handle129.from_buffer_copy(b), 1)
            self.ptr.append(p)
        self.ps = torch.tensor([p.value for p in self.ptr], dtype=torch.int64, device=x.device)
        self.flag = torch.ones(1, device=x.device, dtype=torch.int32)
        self.live = True

    def barrier(self):
        dist.all_reduce(self.flag, op=dist.ReduceOp.MAX, group=self.g)

    def publish(self, x):
        assert self.live and x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape == (16384, 2048)
        self.call(
            'MemcpyAsync',
            self.buf,
            _P129(x.data_ptr()),
            C.c_size_t(self.size),
            3,
            _P129(torch.musa.current_stream().musa_stream),
        )
        self.barrier()

    def read(self, c, z, y, keep):
        pull129[(131072,)](self.ps, c, z, y, self.r, 1024, keep, 1, num_warps=4)
        self.barrier()
        _stat129[int(keep)] += 1

    def close(self):
        # All local readers must finish before unmapping; owners free last.
        if not self.live:
            return
        self.barrier()
        torch.musa.synchronize()
        for j, p in enumerate(self.ptr):
            if self.r != j:
                self.call('IpcCloseMemHandle', p)
        self.barrier()
        torch.musa.synchronize()
        self.call('Free', self.buf)
        self.live = False
        _stat129[2] += 1


_ipc129 = None
_stat129 = [0] * 4
atexit.register(lambda: print(f'IPC129 rank={os.environ["RANK"]} hits={_stat129}', flush=True))


def close_ipc_dispatch():
    """Run collectively on normal train end, before process groups are destroyed."""
    global _ipc129
    if _ipc129 is not None:
        _ipc129.close()
        _ipc129 = None
