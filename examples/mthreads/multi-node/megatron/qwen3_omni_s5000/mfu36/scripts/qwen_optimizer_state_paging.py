import os

"""Keep BF16 Adam moments and master remainders off device during forward/backward."""

import torch
from functools import wraps

_STATE_DTYPES = {
    'exp_avg': torch.bfloat16,
    'exp_avg_sq': torch.bfloat16,
    'master_param': torch.int16,
}


class OptimizerStatePager:
    def __init__(self, optimizers):
        self.optimizers = tuple(optimizers)
        self.host = {}
        self.paged = []
        self.stream = torch.musa.Stream()
        self.pending = None
        self.outgoing = None
        self.sent = [0, 0, 0, 0]
        self.stats = [0, 0, 0, 0, 0]

    def prefetch43(self, grad):
        self.stats[0] += 1
        if self.paged:
            assert self.pending is None
            staged = [(s, k, torch.empty_like(h, device=dev), h) for s, k, dev, h in self.paged]
            self.stream.wait_stream(torch.musa.current_stream())
            with torch.musa.stream(self.stream):
                for s, k, value, h in staged:
                    value.copy_(h, non_blocking=True)
                event = torch.musa.Event()
                event.record()
            self.pending = (event, staged)
            self.stats[1] += 1
        return grad

    def evict(self):
        self.restore()
        copies = []
        buffers = {}
        for optimizer in self.optimizers:
            for parameter, state in optimizer.state.items():
                for name, dtype in _STATE_DTYPES.items():
                    value = state.get(name)
                    if value is None or value.dtype != dtype or value.device.type not in ('musa', 'cuda'):
                        continue
                    key = (parameter, name)
                    host = self.host.get(key)
                    if host is None or host.shape != value.shape:
                        host = torch.empty_like(value, device='cpu', pin_memory=True)
                    buffers[key] = host
                    copies.append((state, name, value, host))
        if not copies:
            self.host = buffers
            return 0
        assert self.outgoing is None
        self.stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(self.stream):
            for _, _, value, host in copies:
                host.copy_(value, non_blocking=True)
            done = torch.musa.Event()
            done.record()
        self.outgoing = (done, copies)
        self.sent[0] += 1
        for state, name, value, host in copies:
            state[name] = host
            self.paged.append((state, name, value.device, host))
        self.host = buffers
        return sum(host.numel() * host.element_size() for host in buffers.values())

    def release43(self):
        if self.outgoing is not None:
            event, copies = self.outgoing
            self.sent[1] += int(event.query())
            event.synchronize()
            if self.sent[0] == 1:
                for _, _, value, host in copies:
                    assert torch.equal(value.cpu(), host)
                    self.sent[2] += 1
                    self.sent[3] += host.numel() * host.element_size()
            self.outgoing = None

    def restore(self):
        self.release43()
        if self.pending is not None:
            event, staged = self.pending
            self.stats[2] += int(event.query())
            torch.musa.current_stream().wait_event(event)
            for s, k, value, h in staged:
                if self.stats[1] == 1:
                    assert torch.equal(value.cpu(), h)
                    self.stats[3] += 1
                    self.stats[4] += value.numel() * value.element_size()
                s[k] = value
            self.pending = None
            self.paged.clear()
        if not self.paged:
            return
        # Stage all allocations before publishing them so a failed restore leaves
        # the original CPU state available. Adam follows these copies on the stream.
        restored = [(state, name, host.to(device, non_blocking=True)) for state, name, device, host in self.paged]
        for state, name, value in restored:
            state[name] = value
        self.paged.clear()


def install(trainer, rank):
    from transformer_engine.pytorch.optimizers import FusedAdam

    optimizer = trainer.optimizer
    if getattr(optimizer.step, '_qwen_state_paging', False):
        return
    chain = getattr(optimizer, 'chained_optimizers', (optimizer,))
    fused = [
        inner.optimizer
        for inner in chain
        if isinstance(getattr(inner, 'optimizer', None), FusedAdam) and not inner.optimizer.capturable
    ]
    if not fused:
        raise RuntimeError('Optimizer state paging requires a non-capturable TE FusedAdam shard')
    import atexit
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    assert len(chain) == 2 and all(
        isinstance(o, DistributedOptimizer)
        and not o.ddp_config.overlap_param_gather
        and not o.ddp_config.use_megatron_fsdp
        for o in chain
    )
    first, last = chain
    assert len(first.model_chunks) == len(last.model_chunks) == 1 and first.model_chunks[0] is last.model_chunks[0]
    chunk = first.model_chunks[0]
    groups = chunk.bucket_groups + chunk.expert_parallel_bucket_groups
    assert len(groups) == 2
    counters = [0, 0, 0, 0]
    sync0 = first.start_param_sync_for_bucket_group_subset
    sync1 = last.start_param_sync_for_bucket_group_subset
    buckets = [b for g in groups for b in g.buckets]
    assert all(b.param_data is not None and b.param_data.is_contiguous() for b in buckets)

    def delay42():
        assert counters[0] == counters[1]
        counters[0] += 1

    def once42():
        assert counters[0] == counters[1] + 1
        sync1()
        counters[1] += 1
        if counters[1] == 1:
            # Compare every buffer element after both updates against a second identical collect.
            refs = [b.param_data.detach().view(-1).cpu() for b in buckets]
            sync0()
            for b, ref in zip(buckets, refs):
                x = b.param_data.detach().view(-1)
                for part, t in zip(x.split(64 * 1024 * 1024), ref.split(64 * 1024 * 1024)):
                    assert torch.equal(t, part.cpu())
                    counters[2] += part.numel()
            print(f'ONCE42 rank={rank} elements={counters[2]}', flush=True)

    first.start_param_sync_for_bucket_group_subset = delay42
    last.start_param_sync_for_bucket_group_subset = once42
    raw = chunk._start_bucket_group_param_sync

    def counted(*a, **kw):
        counters[3] += 1
        return raw(*a, **kw)

    chunk._start_bucket_group_param_sync = counted
    atexit.register(lambda: print(f'ONCE42 rank={rank} hits={counters}', flush=True))
    pager = OptimizerStatePager(fused)
    import qwen_windowed_moe as window

    window._pager43 = pager
    atexit.register(lambda: print(f'OUT43 rank={rank} hits={pager.sent}', flush=True))
    atexit.register(lambda: print(f'PRE43 rank={rank} hits={pager.stats}', flush=True))
    original_train = trainer.train_step
    original_update = optimizer.step
    reported_bytes = None

    @wraps(original_update)
    def optimizer_step(*args, **kwargs):
        pager.restore()
        return original_update(*args, **kwargs)

    @wraps(original_train)
    def train_step(*args, **kwargs):
        nonlocal reported_bytes
        nbytes = pager.evict()
        if nbytes != reported_bytes:
            print(f'QWEN_OPTIMIZER_STATE_PAGING rank={rank} bytes={nbytes}', flush=True)
            reported_bytes = nbytes
        try:
            result = original_train(*args, **kwargs)
        except BaseException as error:
            try:
                pager.restore()
            except Exception as restore_error:
                error.add_note(f'Optimizer state remains in pinned host memory: {restore_error}')
            raise
        # Preserve device residency for checkpoint and evaluation callbacks.
        pager.restore()
        return result

    optimizer_step._qwen_state_paging = True
    optimizer.step = optimizer_step
    trainer.train_step = train_step
