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
        self.pending = None
        self.stream = None
        self.remaining = 0
        self.launched = 0
        self.joined = 0
        self.ready = 0
        self.shortage = 0
        self.verified_bytes = 0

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

    def prefetch(self):
        if not self.paged or self.pending is not None:
            return
        # The first pipeline stage is draining. Only one microbatch remains.
        # Allocate on the training stream. Leave headroom for its backward.
        size = sum(h.numel() * h.element_size() for _, _, _, h in self.paged)
        used = torch.musa.memory_allocated()
        if self.launched == 0:
            print(f'QWEN_DRAIN_ALLOC used={used} bytes={size}', flush=True)
        if used + size > 60 * 1024**3:
            self.shortage += 1
            return
        copies = [(state, name, torch.empty_like(host, device=device), host)
                  for state, name, device, host in self.paged]
        self.stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(self.stream):
            for _, _, value, host in copies:
                value.record_stream(self.stream)
                value.copy_(host, non_blocking=True)
            done = torch.musa.Event()
            done.record()
        self.pending = (done, copies)
        self.launched += 1

    def restore(self):
        self.remaining = 0
        if self.pending is not None:
            done, copies = self.pending
            self.ready += int(done.query())
            torch.musa.current_stream().wait_event(done)
            if self.joined == 0:
                from time import perf_counter

                start = perf_counter()
                verified = 0
                # Independently run the synchronous baseline on the training stream.
                # Compare on device to avoid CPU reads from pinned DMA buffers.
                for _, _, value, host in copies:
                    reference = host.to(device=value.device, non_blocking=True)
                    if not torch.equal(value.view(torch.int16), reference.view(torch.int16)):
                        raise RuntimeError('Optimizer prefetch changed state')
                    verified += host.numel() * host.element_size()
                    del reference
                self.verified_bytes = verified
                print(f'QWEN_DRAIN_CHECK total={perf_counter() - start:.4f}', flush=True)
            for state, name, value, _ in copies:
                state[name] = value
            self.joined += 1
            self.pending = None
            self.paged.clear()
            return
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
    if os.environ.get('QWEN_DRAIN_PREFETCH') == '1':
        import atexit
        from megatron.core import parallel_state
        from megatron.core.pipeline_parallel import schedules
        if (parallel_state.get_pipeline_model_parallel_world_size() != 2
                or parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None):
            raise RuntimeError('Drain prefetch expects non-interleaved PP2')
        if parallel_state.get_pipeline_model_parallel_rank() == 0:
            pager.stream = torch.musa.Stream()
            original_backward = schedules.backward_step

            @wraps(original_backward)
            def backward_step(*args, **kwargs):
                if pager.remaining:
                    pager.remaining -= 1
                    if pager.remaining == 0:
                        pager.prefetch()
                return original_backward(*args, **kwargs)

            schedules.backward_step = backward_step

        def report():
            print(
                f'QWEN_DRAIN rank={rank} started={pager.launched} joined={pager.joined} '
                f'ready={pager.ready} skipped={pager.shortage} verified={pager.verified_bytes} '
                f'pending={int(pager.pending is not None)}',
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
        if nbytes and pager.stream is not None:
            # Swift passes its own count to the schedule. The Megatron-LM
            # training entry point and its global calculator are not used.
            pager.remaining = trainer.args.num_microbatches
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
