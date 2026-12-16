"""Keep BF16 Adam moments and master remainders off device during forward/backward."""

import os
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
        # Keep the device allocations live until the DMA reads have completed.
        try:
            for _, _, value, host in copies:
                host.copy_(value, non_blocking=True)
        finally:
            torch.musa.current_stream().synchronize()
        for state, name, value, host in copies:
            state[name] = host
            self.paged.append((state, name, value.device, host))
        self.host = buffers
        return sum(host.numel() * host.element_size() for host in buffers.values())

    def restore(self):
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
    if os.environ.get('QWEN_ONE_GATHER') == '1':
        from qwen_one_gather import install as install_gather

        install_gather(optimizer, rank)
    if getattr(optimizer.step, '_qwen_state_paging', False):
        return
    chain = getattr(optimizer, 'chained_optimizers', (optimizer, ))
    fused = [
        inner.optimizer for inner in chain
        if isinstance(getattr(inner, 'optimizer', None), FusedAdam) and not inner.optimizer.capturable
    ]
    if not fused:
        raise RuntimeError('Optimizer state paging requires a non-capturable TE FusedAdam shard')
    pager = OptimizerStatePager(fused)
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
            print(f"QWEN_OPTIMIZER_STATE_PAGING rank={rank} bytes={nbytes}", flush=True)
            reported_bytes = nbytes
        try:
            result = original_train(*args, **kwargs)
        except BaseException as error:
            try:
                pager.restore()
            except Exception as restore_error:
                error.add_note(f"Optimizer state remains in pinned host memory: {restore_error}")
            raise
        # Preserve device residency for checkpoint and evaluation callbacks.
        pager.restore()
        return result

    optimizer_step._qwen_state_paging = True
    optimizer.step = optimizer_step
    trainer.train_step = train_step
