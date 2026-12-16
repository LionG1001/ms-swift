"""Share the pinned Megatron deferred parameter gather between BF16 optimizers."""
import atexit
import os
import torch
from collections import Counter
from functools import wraps


def _digest(groups):
    # Validation mode only. Hash the full BF16 buffers, including their padding, in bounded host chunks.
    import hashlib

    result = []
    for group in groups:
        for bucket in group.buckets:
            h = hashlib.sha256()
            data = bucket.param_data.detach().view(torch.uint8).view(-1)
            for block in data.split(32 << 20):
                h.update(memoryview(block.cpu().numpy()))
            result.append((data.numel(), h.hexdigest()))
    return result


def install(optimizer, rank):
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.layer_wise_optimizer import _bucket_is_managed_by_layer_wise_optimizer as managed
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    step = optimizer.step_with_ready_grads
    if getattr(step, '_qwen_one_gather', False):
        return
    chain = tuple(getattr(optimizer, 'chained_optimizers', ()))
    if (type(optimizer) is not ChainedOptimizer or len(chain) != 2 or not optimizer.config.bf16
            or optimizer.config.overlap_param_gather_with_optimizer_step
            or optimizer.config.reuse_grad_buf_for_mxfp8_param_ag
            or not hasattr(optimizer, '_step_with_deferred_mxfp8_param_sync')):
        raise RuntimeError('Expected the pinned BF16 Megatron optimizer chain')
    if any(
            type(o) is not DistributedOptimizer or o.ddp_config.overlap_param_gather or o.ddp_config.use_megatron_fsdp
            or len(o.model_chunks) != 1 for o in chain):
        raise RuntimeError('Only synchronous single-chunk distributed optimizers are supported')
    chunk = chain[0].model_chunks[0]
    if chain[1].model_chunks[0] is not chunk or chunk.config.fp8 or getattr(chunk.config, 'fp4', None):
        raise RuntimeError('Expected one shared BF16 model chunk')
    groups = tuple(chunk.bucket_groups + chunk.expert_parallel_bucket_groups)
    if (not groups or not all(g.buckets for g in groups) or len({id(g)
                                                                 for g in groups}) != len(groups)
            or any(
                managed(b, default_for_untagged=False) or b.param_data is None or b.param_data.dtype != torch.bfloat16
                or not b.param_data.is_contiguous() for g in groups for b in g.buckets)):
        raise RuntimeError('Expected distinct distributed-optimizer BF16 buckets')
    verify = os.environ.get('QWEN_VERIFY_GATHER') == '1'
    counts = Counter()
    original = chunk._start_bucket_group_param_sync
    seen = None

    @wraps(original)
    def observe(group, *args, **kwargs):
        if seen is not None:
            seen.append(id(group))
        return original(group, *args, **kwargs)

    @wraps(step)
    @torch.no_grad()
    def run(*args, **kwargs):
        nonlocal seen
        if args or kwargs or seen is not None or any(getattr(o, '_defer_param_sync', False) for o in chain):
            raise RuntimeError('Unexpected nested or nonstandard optimizer step')
        seen = []
        try:
            # Megatron uses this helper for shared MXFP8 buffers. It only defers synchronization
            # and deduplicates groups by identity. It does not enable quantization or buffer reuse.
            ok = optimizer._step_with_deferred_mxfp8_param_sync()
            if ok:
                if seen != [id(group) for group in groups]:
                    raise RuntimeError('Missing, repeated or reordered parameter gather')
                counts['steps'] += 1
                counts['groups'] += len(seen)
        finally:
            seen = None
        if verify and ok and counts['steps'] == 1:
            values = _digest(groups)
            chain[-1].start_param_sync_for_bucket_group_subset()
            if values != _digest(groups):
                raise RuntimeError('The second parameter gather changed model weights')
            counts['verified_bytes'] = sum(size for size, _ in values)
            print(f"QWEN_GATHER_VERIFY rank={rank} bytes={counts['verified_bytes']}", flush=True)
        return ok

    run._qwen_one_gather = True
    chunk._start_bucket_group_param_sync = observe
    optimizer.step_with_ready_grads = run
    atexit.register(lambda: print(f'QWEN_ONE_GATHER rank={rank} counts={dict(counts)}', flush=True))
