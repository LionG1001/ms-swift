"""Fan out BF16 rows to local experts from EP4 peers in both directions."""
import ctypes as C
import os
import qwen_compact_permutation as compact
import torch
from qwen_runtime import VERIFY_WARMUP
from torch import distributed as dist


def _use_local_rows(peers):
    # Both EP groups write into the opposite group's relay segments. The
    # direct/relay boundary has to match across all eight devices.
    if [p[0] for p in peers] != list(range(8)):
        raise RuntimeError('Inconsistent local MUSA device ordering')
    return all(p[2] for p in peers)


def _push_enabled(peers, pushed):
    # The two local EP groups share relay storage and must agree on its boundary.
    if len(peers) != 8 or any(p[4] != pushed or p[5] != pushed or (pushed and not p[2]) for p in peers):
        raise RuntimeError('EP4 push layout mismatch')
    return pushed


def _library(path):
    lib = C.CDLL(path)
    ptr, integer = C.c_void_p, C.c_int
    signatures = {
        'set_sum_grid': (integer, [ptr, integer]),
        'begin_join': (integer, [ptr, ptr, ptr, integer, ptr]),
        'finish_join': (integer, [ptr, ptr, ptr, ptr, ptr]),
        'fold_add': (integer, [ptr, ptr, ptr, integer, ptr, ptr, ptr, ptr]),
        'handle_size': (C.c_size_t, []),
        'pushed_layout': (integer, []),
        'fanout_error': (C.c_char_p, [integer]),
        'create_arena': (integer, [C.POINTER(ptr), integer, integer, ptr]),
        'connect_arena': (integer, [ptr, ptr]),
        'route_packets': (integer, [ptr, ptr, ptr, integer, ptr]),
        'publish': (integer, [ptr, ptr, ptr]),
        'publish_local': (integer, [ptr, ptr, ptr]),
        'consume_local': (integer, [ptr, ptr, ptr, ptr, ptr, integer, ptr, ptr, ptr, ptr]),
        'consume': (integer, [ptr, ptr, ptr, ptr, ptr, integer, ptr]),
        'fold_nonempty': (integer, [ptr, ptr, ptr, ptr, ptr, ptr, ptr, integer, ptr]),
        'fold_rows': (integer, [ptr, ptr, ptr, ptr, ptr, ptr, ptr, integer, ptr]),
        'read_timeout': (integer, [ptr, C.POINTER(C.c_uint)]),
        'disconnect_arena': (integer, [ptr]),
        'release_arena': (integer, [ptr]),
    }
    for name, (result, params) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, params
    return lib


def _reduction_order(group, device):
    """Identify the row-wise BF16 sum chain of this EP group's native collective."""
    from itertools import combinations

    lane = dist.get_rank(group)
    others = [i for i in range(4) if i != lane]
    # Private CPU RNG. Do not advance any of the model's random streams.
    gen = torch.Generator(device='cpu').manual_seed(22531)
    x = torch.randn((4, 2048), dtype=torch.float32, device='cpu', generator=gen).bfloat16()
    data = x[lane].to(device).expand(65536, -1).contiguous()
    result = data.new_empty((16384, 2048))
    dist.reduce_scatter_tensor(result, data, group=group)
    words = result.cpu().view(torch.int16)
    # In a ring, the owner is the last addend. Validate every element and
    # reject ambiguous rows or other accumulation algorithms for the whole group.
    matches = torch.zeros(16384, device='cpu', dtype=torch.int32)
    order = torch.zeros_like(matches, dtype=torch.uint8)
    for a, b in combinations(others, 2):
        c, = [i for i in others if i != a and i != b]
        expected = ((x[a] + x[b]) + x[c]) + x[lane]
        selected = (words == expected.view(torch.int16)).all(dim=1)
        matches += selected
        order[selected] = a | (b << 2) | (c << 4) | (lane << 6)
    valid = (matches == 1).all().int().reshape(1).to(device)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
    return order.to(device) if valid.item() else None


class Fanout:

    def __init__(self, parent=None):
        from megatron.core import parallel_state
        from megatron.core.transformer.moe.token_dispatcher import MoEAllGatherTokenDispatcher

        self.rank = dist.get_rank()
        device = torch.musa.current_device()
        self.device = torch.device('musa', device)
        self.group = parallel_state.get_expert_tensor_and_model_parallel_group()
        first = self.rank // 4 * 4
        if (dist.get_world_size() != 16 or device != self.rank % 8
                or dist.get_process_group_ranks(self.group) != list(range(first, first + 4))):
            raise ValueError('Expected two hosts with contiguous, node-local EP4 groups')
        self.rows = 16384 if parent is None else 2048
        if parent is not None:
            self.control = parent.control
        for start in ((0, 8) if parent is None else ()):
            group = dist.new_group(list(range(start, start + 8)), backend='gloo')
            if start <= self.rank < start + 8:
                self.control = group

        self.fold_calls = [0, 0]
        self.route_ipc = False
        self.packet_calls = [0, 0]
        self.packet_checks = [0, 0]
        if parent is None:
            self.order = _reduction_order(self.group, self.device)
            print(f'QWEN_EP_FOLD rank={self.rank} calibrated={self.order is not None}', flush=True)
            self.lib = _library(os.environ['QWEN_EP_FANOUT_LIBRARY'])
        else:
            import qwen_last_plan as last_plan
            if parent.order is None or self.rank < 8 or self.rows != 2 * last_plan.N:
                raise RuntimeError('Missing EP calibration for compact last block')
            self.order = parent.order[:self.rows]
            self.lib = _library(os.environ['LAST_EP_LIBRARY'])
        self.handle = C.c_void_p()
        token = C.create_string_buffer(self.lib.handle_size())
        self.check(self.lib.create_arena(C.byref(self.handle), device, 1, token))
        peers = [None] * 8
        request = os.environ.get('QWEN_SELF_ROWS') == '1'
        skip_empty = os.environ.get('QWEN_SKIP_EMPTY_FOLD') == '1' and self.order is not None
        pushed = bool(self.lib.pushed_layout())
        expected_push = parent is None and os.environ.get('QWEN_PUSH_ROWS') == '1'
        dist.all_gather_object(
            peers, (device, token.raw, request, skip_empty, pushed, expected_push), group=self.control)
        self.push_rows = _push_enabled(peers, pushed)
        self.skip_empty = all(p[3] for p in peers)
        self.fold_checks = [0, 0]
        if parent is None:
            print(f'QWEN_SKIP_EMPTY_FOLD rank={self.rank} active={self.skip_empty}', flush=True)
        self.local_rows = _use_local_rows(peers)
        self.local_input = None
        self.local_checks = [0, 0]
        if parent is None:
            print(f'QWEN_SELF_ROWS rank={self.rank} active={self.local_rows}', flush=True)
        if parent is None:
            grid = int(os.environ.get('QWEN_EP_SUM_BLOCKS', '480'))
            self.check(self.lib.set_sum_grid(self.handle, grid))
            print(f'EP_SUM_GRID rank={self.rank} blocks={grid}', flush=True)
        self.check(self.lib.connect_arena(self.handle, b''.join(p[1] for p in peers)))
        self.done = torch.musa.Event()
        self.last_stream = None
        self.writer = None
        self.calls = [0, 0]
        self.early_map = os.environ.get('QWEN_EARLY_MAP') == '1'
        self.pending_map = None
        self.early_hits = 0
        self.warmup = True
        self.enabled = None
        self.dispatcher = MoEAllGatherTokenDispatcher
        self.small = None
        self.join_handle = self.join_state = None
        if parent is None and os.environ.get('QWEN_ROUTE_JOIN') == '1':
            if not self.skip_empty:
                raise RuntimeError('Sparse BF16 EP required')
            self.join_stream = torch.musa.Stream(device=self.device)
            self.join_handle = C.c_void_p()
            self.check(self.lib.create_arena(C.byref(self.join_handle), device, -1, token))
            buffers = [None] * 8
            dist.all_gather_object(buffers, token.raw, group=self.control)
            self.check(self.lib.connect_arena(self.join_handle, b''.join(buffers)))
        if parent is None:
            self.dispatcher._qwen_fanout = self
            if self.rank >= 8 and os.environ.get('QWEN_LAST_COMPACT') == '1':
                self.small = Fanout(self)
        else:
            # First use in layer 48 only after the original EP4 vote in layer 19.
            self.warmup = False
            self.enabled = self.route_ipc = True

    def check(self, code):
        if code:
            message = self.lib.fanout_error(code).decode()
            raise RuntimeError(f'EP4 fanout failed ({code}) {message}')

    def eligible(self, group, x):
        from transformer_engine.pytorch import permutation

        # The first TE dispatch selects its row-map ABI. Vote once before any
        # member replaces a collective. This recipe uses fixed-size PP inputs.
        if self.warmup:
            self.warmup = False
            return False
        supported = (
            group is self.group and x.shape == (self.rows, 2048) and x.dtype == torch.bfloat16
            and x.device == self.device and getattr(permutation, 'use_musa_kernel', None) is True)
        if self.enabled is None:
            # All lanes must select the same transport, even if one requested a fallback.
            requested = os.environ.get('QWEN_ROUTE_IPC') == '1'
            vote = x.new_tensor([int(supported), int(requested)], dtype=torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group)
            supported_all, requested_all = vote.tolist()
            self.enabled = bool(supported_all)
            self.route_ipc = self.enabled and bool(requested_all)
            print(f'QWEN_EP_FANOUT rank={self.rank} active={self.enabled}', flush=True)
        if self.enabled and not supported:
            raise RuntimeError('EP4 fanout requires a fixed layout throughout training')
        return self.enabled

    def prepare_mapping(self, mask, probs, counts, reverse, slots=None):
        if self.pending_map is not None or self.writer is None:
            raise RuntimeError('Expected one mapping per EP4 publication')
        index, packed = compact.build_mapping(mask, probs, reverse, counts=counts, slots=slots)
        ready = torch.musa.current_stream(self.device).record_event()
        self.pending_map = (mask.data_ptr(), probs.data_ptr(), index, packed, ready)

    def take_mapping(self, mask, probs):
        if self.pending_map is None or self.pending_map[:2] != (mask.data_ptr(), probs.data_ptr()):
            raise RuntimeError('Unexpected EP4 mapping inputs')
        _, _, index, packed, ready = self.pending_map
        self.pending_map = None
        stream = torch.musa.current_stream(self.device)
        stream.wait_event(ready)
        index.record_stream(stream)
        packed.record_stream(stream)
        self.early_hits += 1
        return index, packed

    def packets(self, x, y, *, reduce):
        dtype = torch.bfloat16 if reduce else torch.int32
        src, dst = (4 * self.rows, self.rows) if reduce else (self.rows, 4 * self.rows)
        if (self.writer is not None or x.shape != (src, 8) or y.shape != (dst, 8)
                or any(t.device != self.device or t.dtype != dtype or not t.is_contiguous() for t in (x, y))):
            raise RuntimeError('Invalid EP route packet buffers or pending publish')
        stream = torch.musa.current_stream(self.device)
        if self.last_stream is not None and self.last_stream != stream.musa_stream:
            stream.wait_event(self.done)
        if self.join_state is not None:
            if not reduce:
                raise RuntimeError('Interleaved route packet during reverse EP4')
            self.check(self.lib.route_packets(self.join_handle, x.data_ptr(), y.data_ptr(), 1, stream.musa_stream))
            self.packet_calls[1] += 1
            return
        self.check(self.lib.route_packets(self.handle, x.data_ptr(), y.data_ptr(), int(reduce), stream.musa_stream))
        self.done.record(stream)
        self.last_stream = stream.musa_stream
        self.packet_calls[int(reduce)] += 1

    def publish(self, x):
        stream = torch.musa.current_stream(self.device)
        if (self.writer is not None or x.shape != (self.rows, 2048) or x.dtype != torch.bfloat16
                or x.device != self.device or not x.is_contiguous()):
            raise RuntimeError('Unexpected EP4 publish state or buffer')
        if self.last_stream is not None and stream.musa_stream != self.last_stream:
            stream.wait_event(self.done)
        # A contiguous backward input may be a temporary. Keep the source
        # alive until the consumer has been submitted on the same stream.
        if self.local_rows:
            version = x._version
            self.check(self.lib.publish_local(self.handle, x.data_ptr(), stream.musa_stream))
            self.local_input = (x, version)
        else:
            self.check(self.lib.publish(self.handle, x.data_ptr(), stream.musa_stream))
        x.record_stream(stream)
        self.writer = stream.musa_stream

    def fanout(self, index, rows, probs=None):
        stream = torch.musa.current_stream(self.device)
        if (index.shape != (4 * self.rows, 8) or index.dtype != torch.int64 or not index.is_contiguous()
                or index.device != self.device or stream.musa_stream != self.writer):
            raise RuntimeError('Unexpected EP4 consume state or row mapping')
        output = torch.empty((rows, 2048), device=self.device, dtype=torch.bfloat16)
        weights = None
        if probs is not None:
            if (probs.shape != index.shape or probs.dtype != output.dtype or probs.device != self.device
                    or not probs.is_contiguous()):
                raise ValueError('Invalid compact EP4 probabilities')
            weights = probs.new_empty(rows)
        args = (self.handle, index.data_ptr(), None if probs is None else probs.data_ptr(), output.data_ptr(),
                None if weights is None else weights.data_ptr(), rows, stream.musa_stream)
        if self.local_rows:
            self._consume_local(args, output, weights)
        else:
            self.check(self.lib.consume(*args))
        self.done.record(stream)
        self.last_stream = stream.musa_stream
        self.writer = None
        self.calls[int(probs is None)] += 1
        return output, weights

    def _consume_local(self, args, output, weights):
        source, version = self.local_input
        if source._version != version:
            raise RuntimeError('EP4 input changed before scatter')
        direction = int(weights is None)
        verify = VERIFY_WARMUP and output.numel() > 0 and self.local_checks[direction] < 4
        ref = torch.empty_like(output) if verify else None
        ref_p = torch.empty_like(weights) if verify and weights is not None else None
        self.check(
            self.lib.consume_local(*args, source.data_ptr(),
                                   ref.data_ptr() if verify else None,
                                   ref_p.data_ptr() if ref_p is not None else None))
        self.local_input = None
        if verify:
            if not torch.equal(output.view(torch.int16), ref.view(torch.int16)):
                raise RuntimeError('EP4 local row output mismatch')
            if ref_p is not None and not torch.equal(weights.view(torch.int16), ref_p.view(torch.int16)):
                raise RuntimeError('EP4 local row weight mismatch')
            self.check_completion()
            self.local_checks[direction] += 1

    def fold(self, index, x, dp=None, *, order=None):
        if order is None:
            order = self.order
        direction = int(dp is not None)
        if self.rows != 16384 and not self.fold_calls[direction]:
            # New last-layer shape. Complete local first-use work before a peer begins spinning.
            import time
            torch.musa.synchronize(self.device)
            self.check_completion()
            ready = time.monotonic()
            print(f'LAST_ARRIVE rank={self.rank} backward={direction} t={ready:.6f}', flush=True)
            dist.barrier(group=self.control)
            print(f'LAST_RELEASE rank={self.rank} backward={direction} wait={time.monotonic() - ready:.6f}', flush=True)
        stream = torch.musa.current_stream(self.device)
        if (self.order is None or self.writer is not None or x.ndim != 2 or x.shape[1] != 2048
                or x.dtype != torch.bfloat16 or x.device != self.device or index.shape != (4 * self.rows, 8)
                or index.dtype != torch.int64 or not index.is_contiguous() or index.device != self.device):
            raise RuntimeError('Unexpected EP4 reduction state or buffer')
        x = x.contiguous()
        packed = None
        if dp is not None:
            if dp.shape != (x.shape[0], ) or dp.dtype != x.dtype or dp.device != self.device:
                raise ValueError('Unexpected EP4 probability gradient')
            dp = dp.contiguous()
            packed = dp.new_empty(index.shape)
        y = x.new_empty((self.rows, 2048))
        if self.last_stream is not None and stream.musa_stream != self.last_stream:
            stream.wait_event(self.done)
        before = (self.handle, index.data_ptr(), x.data_ptr(), None if dp is None else dp.data_ptr())
        after = (x.shape[0], stream.musa_stream)
        fn = self.lib.fold_nonempty if self.skip_empty else self.lib.fold_rows
        if dp is not None and not dp.numel():
            packed.zero_()
        self.check(fn(*before, None if packed is None else packed.data_ptr(), order.data_ptr(), y.data_ptr(), *after))
        if VERIFY_WARMUP and self.skip_empty and self.fold_checks[direction] < 4:
            # All peers enter a second, complete epoch, including empty expert ranks.
            ref = torch.empty_like(y)
            ref_p = torch.empty_like(packed) if packed is not None else None
            if dp is not None and not dp.numel():
                ref_p.zero_()
            self.check(
                self.lib.fold_rows(*before, None if ref_p is None else ref_p.data_ptr(), order.data_ptr(),
                                   ref.data_ptr(), *after))
            self.check_completion()
            if not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                raise RuntimeError('EP4 nonempty row sum mismatch')
            if ref_p is not None and not torch.equal(packed.view(torch.int16), ref_p.view(torch.int16)):
                raise RuntimeError('EP4 nonempty probability gradient mismatch')
            self.fold_checks[direction] += 1
        self.done.record(stream)
        self.last_stream = stream.musa_stream
        self.fold_calls[int(dp is not None)] += 1
        return y, packed

    def check_completion(self):
        epoch = C.c_uint()
        self.check(self.lib.read_timeout(self.handle, C.byref(epoch)))
        if epoch.value:
            raise TimeoutError(f'EP4 peer timeout at exchange {epoch.value}')
        if self.join_handle:
            self.check(self.lib.read_timeout(self.join_handle, C.byref(epoch)))
            if epoch.value:
                raise TimeoutError(f'EP4 router gradient timeout {epoch.value}')

    def close(self):
        if self.small is not None:
            arena = self.small
            import qwen_last_fa as last_fa
            import qwen_last_plan as last_plan
            if last_plan.active is not None or last_plan.pending or last_plan.used != last_fa.counts[0]:
                raise RuntimeError('Incomplete last layer batches')
            torch.musa.synchronize(self.device)
            arena.check_completion()
            assert arena.writer is None and arena.pending_map is None and arena.local_input is None
            assert arena.calls == arena.fold_calls == arena.packet_calls == last_fa.counts
            assert arena.skip_empty
            if VERIFY_WARMUP:
                assert arena.fold_checks == [4, 4] and arena.local_checks == [4, 4] and arena.packet_checks == [32, 32]
            print(
                f'LAST_END rank={self.rank} fa={last_fa.counts} ep={arena.calls} fold={arena.fold_calls} '
                f'fold_checks={arena.fold_checks} sparse={last_fa.sparse} packets={arena.packet_calls} '
                f'local_checks={arena.local_checks} packet_checks={arena.packet_checks}',
                flush=True)
            dist.barrier(group=self.control)
            arena.check(arena.lib.disconnect_arena(arena.handle))
            dist.barrier(group=self.control)
            arena.check(arena.lib.release_arena(arena.handle))
        if self.order is not None:
            print(
                f'QWEN_EP_FOLD rank={self.rank} forward={self.fold_calls[0]} backward={self.fold_calls[1]}', flush=True)
        if self.push_rows:
            print(f'QWEN_PUSH_ROWS rank={self.rank} forward={self.calls[0]} backward={self.calls[1]}', flush=True)
        if self.local_rows:
            if self.local_input is not None:
                raise RuntimeError('Unconsumed EP4 rows')
            print(f'QWEN_SELF_ROWS rank={self.rank} calls={self.calls} checks={self.local_checks}', flush=True)
        if self.skip_empty:
            print(
                f'QWEN_SKIP_EMPTY_FOLD rank={self.rank} calls={self.fold_calls} checks={self.fold_checks}', flush=True)
        if any(self.packet_calls):
            print(f'QWEN_ROUTE_IPC rank={self.rank} calls={self.packet_calls} checks={self.packet_checks}', flush=True)
        del self.dispatcher._qwen_fanout
        torch.musa.synchronize(self.device)
        self.check_completion()
        dist.barrier(group=self.control)
        if self.join_state is not None:
            raise RuntimeError('Dangling route join')
        if self.join_handle:
            self.check(self.lib.disconnect_arena(self.join_handle))
        self.check(self.lib.disconnect_arena(self.handle))
        dist.barrier(group=self.control)
        if self.join_handle:
            self.check(self.lib.release_arena(self.join_handle))
        self.check(self.lib.release_arena(self.handle))
        dist.destroy_process_group(self.control)
        if self.early_map:
            print(f'QWEN_EARLY_MAP rank={self.rank} hits={self.early_hits}', flush=True)
        print(f'QWEN_EP_FANOUT rank={self.rank} forward={self.calls[0]} backward={self.calls[1]}', flush=True)


class FromPeers(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, mask, probs, rows, layout):
        arena, reverse = layout[:2]
        state = layout[2] if len(layout) > 2 else None
        ctx.route_join = state if (state is not None and arena.join_handle and x.requires_grad and probs.requires_grad
                                   and x.data_ptr() == state['ptr'] and x.is_contiguous()) else None
        if arena.early_map:
            index, packed = arena.take_mapping(mask, probs)
        else:
            index, packed = compact.build_mapping(mask, probs, reverse)
        y, p = arena.fanout(index, rows, packed)
        transposed = index.T.contiguous()
        ctx.group = arena.group
        ctx.mark_non_differentiable(index, transposed)
        ctx.arena = arena
        ctx.forward_order = arena.order
        ctx.save_for_backward(index if arena.order is not None else transposed, mask)
        return y, p, index, transposed

    @staticmethod
    def backward(ctx, dy, dp, _a, _b):
        # Preserve the local TE reduction, probability gradients and BF16
        # ReduceScatter order. Even an empty expert rank must participate.
        mapping, mask = ctx.saved_tensors
        tokens = mask.shape[0]
        if ctx.arena.order is not None:
            if ctx.route_join is not None and not torch.is_grad_enabled() and ctx.arena.fold_calls[1] >= 4:
                from qwen_route_join import run
                return run(ctx.arena, ctx.route_join, ctx.forward_order, mapping, mask, dy, dp)
            local, packed = ctx.arena.fold(mapping, dy, dp, order=ctx.forward_order)
            dense = dp.new_empty(mask.shape)
            compact._unpack_grad[((tokens + 63) // 64, )](mask, packed, dense, tokens, 64)
            return local, None, dense, None, None
        if dy.numel():
            gathered, dense = compact.unpack_gradients(mapping, mask, dy, dp)
        else:
            gathered = dy.new_zeros((tokens, 2048))
            dense = dp.new_zeros(mask.shape)
        local = gathered.new_empty((tokens // 4, 2048))
        dist.reduce_scatter_tensor(local, gathered.contiguous(), group=ctx.group)
        return local, None, dense, None, None


class ToPeers(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, index, arena, dispatcher, unpermute, combine):
        ctx.save_for_backward(index)
        ctx.arena = arena
        ctx.rows = x.shape[0]
        if arena.order is not None:
            if os.environ.get('QWEN_FOLD_RESIDUAL') == '1':
                from qwen_fold_residual import forward
                return forward(arena, x, index, dispatcher)
            return arena.fold(index, x)[0]
        if ctx.rows:
            restored = unpermute(dispatcher, x)
        else:
            restored = x.new_zeros((65536, 2048))
        return combine(dispatcher, restored)

    @staticmethod
    def backward(ctx, dy):
        index, = ctx.saved_tensors
        ctx.arena.publish(dy.contiguous())
        dx, _ = ctx.arena.fanout(index, ctx.rows)
        return dx, None, None, None, None, None


def install_combine(cls):
    original = cls.combine_preprocess
    combine = cls.token_combine

    def preprocess(self, hidden_states):
        if getattr(self, '_qwen_fanout_index', None) is not None:
            return hidden_states
        return original(self, hidden_states)

    def reduce(self, hidden_states):
        index = getattr(self, '_qwen_fanout_index', None)
        if index is None:
            return combine(self, hidden_states)
        self._qwen_fanout_index = None
        return ToPeers.apply(hidden_states, index, self._qwen_fanout, self, original, combine)

    cls.combine_preprocess = preprocess
    cls.token_combine = reduce
