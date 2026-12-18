"""Keep BF16 Adam moments and master remainders off device during forward/backward."""

import os
import time
import torch
from functools import wraps
from qwen_runtime import VERIFY_WARMUP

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

        self.staged = None
        self.stream = self.pending = None
        self.launched = self.joined = self.ready = self.verified = self.fallback = 0
        self.wait = 0.

    def release(self):
        if self.pending is None:
            return
        start = time.perf_counter()
        event, copies = self.pending
        self.ready += int(event.query())
        event.synchronize()
        self.wait += time.perf_counter() - start
        # Keep every original device allocation alive through the DMA. Compare
        # the first batch to an independent readback before publishing it.
        if VERIFY_WARMUP and self.verified == 0:
            total = 0
            for _, _, value, host in copies:
                image = host.to(value.device, non_blocking=True)
                if not torch.equal(value.view(torch.int16), image.view(torch.int16)):
                    raise RuntimeError('Adam state mismatch at eviction')
                total += host.numel() * host.element_size()
                del image
            self.verified = total
        self.publish(copies)
        self.joined += 1
        self.pending = None

    def publish(self, copies):
        for state, name, value, host in copies:
            state[name] = host
            self.paged.append((state, name, value.device, host))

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
        if self.stream is None:
            try:
                for _, _, value, host in copies:
                    host.copy_(value, non_blocking=True)
            finally:
                torch.musa.current_stream().synchronize()
            self.publish(copies)
        else:
            self.stream.wait_stream(torch.musa.current_stream())
            try:
                with torch.musa.stream(self.stream):
                    for _, _, value, host in copies:
                        host.copy_(value, non_blocking=True)
                    done = torch.musa.Event()
                    done.record()
            except BaseException:
                self.stream.synchronize()
                raise
            self.pending = done, copies
            self.launched += 1
        self.host = buffers
        return sum(host.numel() * host.element_size() for host in buffers.values())

    def restore(self):
        if self.staged is not None:
            self.staged.consume()
        if self.pending is not None:
            self.fallback += 1
            self.release()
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
    if os.environ.get('QWEN_EARLY_EVICT') == '1':
        import atexit
        from megatron.core import parallel_state
        from megatron.core.pipeline_parallel import schedules
        if (parallel_state.get_pipeline_model_parallel_world_size() != 2
                or parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None):
            raise RuntimeError('Early eviction expects non-interleaved PP2')
        if parallel_state.get_pipeline_model_parallel_rank() == 0:
            pager.stream = torch.musa.Stream()
            original_forward = schedules.forward_step

            @wraps(original_forward)
            def forward_step(*args, **kwargs):
                result = original_forward(*args, **kwargs)
                if pager.pending is not None:
                    pager.release()
                return result

            schedules.forward_step = forward_step
            if os.environ.get('QWEN_STAGED_RETURN') == '1':
                if os.environ.get('QWEN_JOINT_FA') != '1':
                    raise RuntimeError('Expected packed attention for staged return')
                from qwen_staged_return import install as install_staged
                pager.staged = install_staged(pager, schedules)

        def report():
            if pager.staged is not None:
                pager.staged.report(rank)
            print(
                f'QWEN_EARLY_EVICT rank={rank} started={pager.launched} joined={pager.joined} '
                f'ready={pager.ready} fallback={pager.fallback} verified={pager.verified} '
                f'pending={int(pager.pending is not None)} wait={pager.wait:.6f}',
                flush=True)

        atexit.register(report)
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
        if nbytes and pager.staged is not None:
            pager.staged.remaining = trainer.args.num_microbatches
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
