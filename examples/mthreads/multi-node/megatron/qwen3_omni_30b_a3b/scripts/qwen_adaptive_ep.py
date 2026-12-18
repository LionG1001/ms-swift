"""One group-local placement per optimizer step. Return gradients to their parameter owner before DDP."""
import functools
import torch
from qwen_balance_plan import choose, itinerary, remap
from torch import distributed as dist


@torch.no_grad()
def exchange(layers, plans, group, *, grads=False):
    """Exchange both projections per moved expert, optionally including their main gradients."""
    rank = dist.get_rank(group)
    peers = dist.get_world_size(group)
    if len(layers) != len(plans):
        raise ValueError('One exchange plan per layer is required')
    if not any(plans):
        return
    jobs = itinerary(plans, rank, peers)
    buffers = []
    # A self packet keeps ranks with no moving expert in the collective.
    splits = [0] * peers
    first = layers[0].experts.linear_fc1.weight0
    for peer, bucket in enumerate(jobs):
        if peer == rank:
            buffers.append(first.new_zeros(128))
            splits[peer] += 128
        for layer, index in bucket:
            experts = layers[layer].experts
            for projection in (experts.linear_fc1, experts.linear_fc2):
                param = getattr(projection, f'weight{index}')
                if not param.is_contiguous() or param.dtype != torch.bfloat16:
                    raise ValueError('Expected contiguous BF16 expert weights')
                buffers.append(param.detach().view(-1))
                splits[peer] += param.numel()
                if grads:
                    grad = param.main_grad
                    if grad.dtype != param.dtype or grad.shape != param.shape or not grad.is_contiguous():
                        raise ValueError('Expected contiguous BF16 accumulated gradients')
                    buffers.append(grad.view(-1))
                    splits[peer] += grad.numel()
    send = torch.cat(buffers)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, output_split_sizes=splits, input_split_sizes=splits, group=group)
    for target, source in zip(buffers, recv.split([t.numel() for t in buffers]), strict=True):
        target.copy_(source)


def set_layout(layers, plans, owners, rank):
    for layer, p, ids in zip(layers, plans, owners, strict=True):
        dispatch = layer.token_dispatcher
        dispatch._qwen_logical_experts = tuple(remap(ids, p)[rank])
        dispatch._qwen_logical_expert_index = None


class Balance:

    def __init__(self, model):
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron.core.transformer.moe.token_dispatcher import MoEAllGatherTokenDispatcher

        self.layers = sorted((m for m in model.modules() if isinstance(m, MoELayer)),
                             key=lambda layer: layer.layer_number)
        import os
        self.slots = None
        if os.environ.get('QWEN_SLOT_BALANCE') == '1':
            import qwen_slot_runtime
            self.slots = qwen_slot_runtime
        self.promote = os.environ.get('QWEN_PROMOTE_WARMUP') == '1'
        if self.promote and self.slots is None:
            raise RuntimeError('Expected expert slot balancing')
        self.active = False
        cfg = model.ddp_config
        if (not self.layers or cfg.overlap_grad_reduce or getattr(cfg, 'overlap_param_gather', False)
                or getattr(model.config, 'virtual_pipeline_model_parallel_size', None) is not None
                or getattr(model.config, 'cuda_graph_impl', 'none') != 'none' or getattr(model.config, 'fp8', None)):
            raise RuntimeError('Adaptive expert placement requires non-overlapping DDP and ordinary PP')
        if getattr(model.config, 'add_bias_linear', False):
            raise RuntimeError('Expected two bias-free expert projections')
        self.group = self.layers[0].token_dispatcher.tp_ep_group
        self.lane = dist.get_rank(self.group)
        self.device = self.layers[0].experts.linear_fc1.weight0.device
        local = []
        for layer in self.layers:
            dispatch = layer.token_dispatcher
            if (not isinstance(dispatch, MoEAllGatherTokenDispatcher) or dispatch.tp_ep_group is not self.group
                    or dispatch.ep_size != 4 or dispatch.tp_size != 1 or len(dispatch.local_expert_indices) != 32):
                raise ValueError('Expected consecutive EP4 dispatchers')
            ids = getattr(dispatch, '_qwen_logical_experts', dispatch.local_expert_indices)
            local.append(ids)
        self.owners = self.gather(local)
        for ids in self.owners:
            if sorted(item for group in ids for item in group) != list(range(128)):
                raise ValueError('Logical experts must be a permutation')
        self.plans = [() for _ in self.layers]
        self.step = 0
        self.moves = 0

    def gather(self, local):
        v = torch.tensor(local, device=self.device, dtype=torch.int32)
        items = torch.empty((4 * len(local), 32), device=self.device, dtype=v.dtype)
        dist.all_gather_into_tensor(items, v, group=self.group)
        return items.view(4, len(local), 32).transpose(0, 1).cpu().tolist()

    def begin(self):
        if self.active:
            raise RuntimeError('Missing previous gradient synchronization')
        self.step += 1
        self.stats = [[0] * 32 for _ in self.layers]
        exchange(self.layers, self.plans, self.group)
        set_layout(self.layers, self.plans, self.owners, self.lane)
        if self.promote and self.step == 2:
            promoted = sum(layer._qwen_promote_after_vote() for layer in self.layers)
            if promoted != 2:
                raise RuntimeError(f'Expected two post-vote expert layers, got {promoted}')
        if self.slots:
            self.slots.begin(self)
        for layer, stats in zip(self.layers, self.stats, strict=True):
            layer.token_dispatcher._qwen_traffic = stats
        self.active = True

    def finish(self):
        if not self.active:
            return
        if self.slots:
            self.slots.finish(self)
        exchange(self.layers, self.plans, self.group, grads=True)
        set_layout(self.layers, [()] * len(self.layers), self.owners, self.lane)
        for layer in self.layers:
            del layer.token_dispatcher._qwen_traffic
        current = self.gather(self.stats)
        baseline = [remap(hist, p) for hist, p in zip(current, self.plans, strict=True)]
        if self.slots:
            self.previous = baseline
        changes = sum(map(len, self.plans))
        self.moves += changes
        self.active = False
        # All members use the same integer inputs, loop order and deterministic tie-breaking.
        self.plans = [choose(hist) for hist in baseline]

        def skew(layout):
            return sum(max(map(sum, hist)) * 4 / max(1, sum(map(sum, hist))) for hist in layout) / len(layout)

        print(
            f'QWEN_ADAPTIVE_EP rank={dist.get_rank()} step={self.step} swapped={changes} '
            f'original={skew(baseline):.5f} actual={skew(current):.5f} total={self.moves}',
            flush=True)


def install():
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel as DDP
    original = DDP.zero_grad_buffer

    @functools.wraps(original)
    def zero(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if not hasattr(self, '_qwen_balance'):
            self._qwen_balance = Balance(self)
        self._qwen_balance.begin()
        return out

    def restore(fn):

        @functools.wraps(fn)
        def run(self, *args, **kwargs):
            state = getattr(self, '_qwen_balance', None)
            if state is not None:
                state.finish()
            return fn(self, *args, **kwargs)

        return run

    DDP.zero_grad_buffer = zero
    DDP.start_grad_sync = restore(DDP.start_grad_sync)
    DDP.finish_grad_sync = restore(DDP.finish_grad_sync)
