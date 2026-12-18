"""Exchange active top-8 routes and probability gradients in their original BF16 precision."""
import os
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from functools import wraps
from qwen_runtime import VERIFY_WARMUP


@triton.jit
def _pack_topk(mask, probs, packets, rows, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    col = tl.arange(0, width)
    source = row[:, None] * width + col[None, :]
    selected = tl.load(mask + source, row[:, None] < rows, False)
    slots = tl.cumsum(selected.to(tl.int32), axis=1) - 1
    assigned = selected & (slots < 8)
    raw = tl.load(probs + source, assigned, 0).to(tl.uint16).to(tl.uint32)
    word = ((col[None, :].to(tl.uint32) + 1) << 16) | raw
    tl.store(packets + row[:, None] * 8 + slots, word, assigned)


def pack_metadata(routing_map, probs):
    packets = torch.zeros((probs.shape[0], 8), device=probs.device, dtype=torch.int32)
    _pack_topk[(triton.cdiv(probs.shape[0], 8), )](
        routing_map,
        probs.view(torch.int16),
        packets,
        probs.shape[0],
        probs.shape[1],
        8,
        num_warps=4,
    )
    return packets


@triton.jit
def _local_packet(entries, lookup, mask, local_probs, local_grad, packed_grad, size, stride_row, stride_col,
                  BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    packet = tl.load(entries + index, index < size, 0).to(tl.uint32)
    expert = (packet >> 16).to(tl.int32) - 1
    col = tl.load(lookup + expert, expert >= 0, -1)
    owned = (index < size) & (col >= 0)
    row = index // 8
    if BACKWARD:
        value = tl.load(local_grad + row * stride_row + col * stride_col, owned, 0)
        tl.store(packed_grad + index, value, index < size)
    else:
        dest = row * 32 + col
        tl.store(mask + dest, 1, owned)
        tl.store(local_probs + dest, (packet & 65535).to(tl.int16), owned)


@triton.jit
def _restore_grad(entries, packed_grad, dense, size, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    packet = tl.load(entries + index, index < size, 0).to(tl.uint32)
    col = (packet >> 16).to(tl.int32) - 1
    present = (index < size) & (col >= 0)
    value = tl.load(packed_grad + index, present, 0)
    tl.store(dense + (index // 8) * 128 + col, value, present)


def unpack_local(packets, lookup):
    shape = (packets.shape[0], 32)
    mask = torch.zeros(shape, dtype=torch.bool, device=packets.device)
    probs = torch.zeros(shape, dtype=torch.bfloat16, device=packets.device)
    size = packets.numel()
    _local_packet[(triton.cdiv(size, 256), )](packets, lookup, mask, probs.view(torch.int16), probs, probs, size, 0, 0,
                                              False, 256)
    return mask, probs


def pack_local_grad(packets, lookup, local_grad):
    packed = local_grad.new_empty(packets.shape)
    size = packets.numel()
    _local_packet[(triton.cdiv(size, 256), )](packets, lookup, packed, packed, local_grad, packed, size,
                                              *local_grad.stride(), True, 256)
    return packed


def restore_grad(packets, grad):
    dense = grad.new_zeros((packets.shape[0], 128))
    size = packets.numel()
    _restore_grad[(triton.cdiv(size, 256), )](packets, grad, dense, size, 256)
    return dense


class LocalRoutes(torch.autograd.Function):

    @staticmethod
    def forward(ctx, route, probs, lookup, group, arena):
        packets = pack_metadata(route, probs)
        ep = dist.get_world_size(group)
        gathered = packets.new_empty((packets.shape[0] * ep, 8))
        ctx.arena = arena
        if arena is None:
            dist.all_gather_into_tensor(gathered, packets, group=group)
        else:
            arena.packets(packets, gathered, reduce=False)
            if VERIFY_WARMUP and arena.packet_checks[0] < 32:
                ref = torch.empty_like(gathered)
                dist.all_gather_into_tensor(ref, packets, group=group)
                if not torch.equal(gathered, ref):
                    raise RuntimeError('Active expert packet mismatch')
                arena.check_completion()
                arena.packet_checks[0] += 1
        mask, local_probs = unpack_local(gathered, lookup)
        ctx.save_for_backward(gathered, lookup)
        ctx.group = group
        ctx.slice = slice(dist.get_rank(group) * packets.shape[0], (dist.get_rank(group) + 1) * packets.shape[0])
        ctx.mark_non_differentiable(mask)
        return mask, local_probs

    @staticmethod
    def backward(ctx, _dmask, dprobs):
        packets, lookup = ctx.saved_tensors
        packed = pack_local_grad(packets, lookup, dprobs)
        own_packets = packets[ctx.slice]
        selected = packed.new_empty(own_packets.shape)
        arena = ctx.arena
        if arena is None:
            dist.reduce_scatter_tensor(selected, packed, group=ctx.group)
        else:
            arena.packets(packed, selected, reduce=True)
            if VERIFY_WARMUP and arena.packet_checks[1] < 32:
                ref = torch.empty_like(selected)
                dist.reduce_scatter_tensor(ref, packed, group=ctx.group)
                if not torch.equal(selected.view(torch.int16), ref.view(torch.int16)):
                    raise RuntimeError('Probability gradient packet mismatch')
                arena.check_completion()
                arena.packet_checks[1] += 1
        return None, restore_grad(own_packets, selected), None, None, None


def install(cls, gather, *, keep_splits=False):
    original = cls.token_dispatch
    streams = {}
    reported = False

    @wraps(original)
    def dispatch(self, hidden, probs):
        nonlocal reported
        config = self.config
        if (hidden.device.type != 'musa' or hidden.dtype != torch.bfloat16 or probs.dtype != torch.bfloat16
                or self.routing_map.dtype != torch.bool or self.tp_size != 1 or self.ep_size != 4
                or config.moe_router_topk != 8 or probs.ndim != 2 or probs.shape[1] != 128
                or self.routing_map.shape != probs.shape or probs.shape[0] == 0 or probs.shape[0] > 65536
                or len(self.local_expert_indices) != 32 or config.moe_permute_fusion
                or getattr(config, 'moe_router_padding_for_fp8', False)
                or getattr(config, 'moe_pad_expert_input_to_capacity', False)):
            return original(self, hidden, probs)
        device = probs.device
        ids = getattr(self, '_qwen_logical_experts', None)
        if ids is None:
            ids = tuple(self.local_expert_indices)
        cached = getattr(self, '_qwen_packet_lookup', None)
        if cached is None or cached[0] != ids or cached[1].device != device:
            columns = [-1] * 128
            for index, expert in enumerate(ids):
                columns[expert] = index
            cached = (ids, torch.tensor(columns, device=device, dtype=torch.int32))
            self._qwen_packet_lookup = cached
        # Activate only after a successful EP4 vote. Preserve this decision on
        # the autograd context so that the first two backwards still use MCCL
        # unless their corresponding forward was recomputed.
        peer = getattr(self, '_qwen_fanout', None)
        use_ipc = peer is not None and peer.route_ipc
        if use_ipc and (self.tp_ep_group is not peer.group or probs.shape[0] != peer.rows):
            raise RuntimeError('EP4 packet topology or size changed after voting')
        local_map, local_probs = LocalRoutes.apply(self.routing_map.contiguous(), probs.contiguous(), cached[1],
                                                   self.tp_ep_group, peer if use_ipc else None)
        self.routing_map = None
        if device not in streams:
            streams[device] = torch.musa.Stream(device=device)
        aux = streams[device]
        aux.wait_stream(torch.musa.current_stream(device))
        arena = getattr(self, '_qwen_fanout', None)
        publish = arena is not None and arena.eligible(self.tp_ep_group, hidden)
        early = publish and arena.early_map
        first = early and os.environ.get('QWEN_COUNTS_FIRST') == '1'
        slots = getattr(self, '_qwen_slots', None)
        if slots is not None and not (first and keep_splits and getattr(self, '_qwen_physical', False)):
            raise RuntimeError('Slot permutation requires early physical splits')
        if early and not first:
            gathered = hidden.contiguous()
            arena.publish(gathered)
            self._qwen_published = True
        with torch.musa.stream(aux):
            local_map.record_stream(aux)
            if early:
                from qwen_compact_permutation import block_counts

                local_probs.record_stream(aux)
                reverse = getattr(self, '_qwen_physical', False)
                counts = block_counts(local_map, reverse)
                totals = counts.sum(dim=1)
                if reverse:
                    totals = totals.flip([0])
            else:
                totals = local_map.sum(dim=0)
            host = torch.empty_like(totals, device='cpu', pin_memory=True)
            host.copy_(totals, non_blocking=True)
            # At most 4 * 65,536 tokens per local expert. Keep the CPU counts in
            # their original dtype and include the INT32 cast in the same event.
            if keep_splits:
                if getattr(self, '_qwen_physical', False):
                    totals = totals.flip([0])
                if slots is not None:
                    totals = totals.index_select(0, slots.order)
                    counts = counts.index_select(0, slots.order)
                self._qwen_local_splits = totals.to(torch.int32)
            ready = aux.record_event()
            if early and not first:
                arena.prepare_mapping(local_map, local_probs, counts, reverse, slots)
        self._qwen_local_packet = (local_map, host, ready)
        if first:
            # Finish the small CPU transfer before occupying the peer links. The auxiliary stream
            # can finish the prefix and map while the consumer prepares the CPU split list.
            torch.musa.current_stream(device).wait_event(ready)
            gathered = hidden.contiguous()
            arena.publish(gathered)
            self._qwen_published = True
            with torch.musa.stream(aux):
                arena.prepare_mapping(local_map, local_probs, counts, reverse, slots)
        elif publish and not early:
            gathered = hidden.contiguous()
            arena.publish(gathered)
            self._qwen_published = True
        elif not publish:
            gathered = gather(hidden, group=self.tp_ep_group, use_global_buffer=True)
        if not reported and (first or os.environ.get('QWEN_COUNTS_FIRST') != '1'):
            print(
                f"QWEN_LOCAL_ROUTE_PACKETS counts_first={first} rank={os.environ.get('RANK', '?')} active", flush=True)
            reported = True
        return gathered, local_probs

    cls.token_dispatch = dispatch
