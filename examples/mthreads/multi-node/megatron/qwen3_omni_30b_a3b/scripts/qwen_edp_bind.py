"""Only wire the single local expert bucket in the verified BF16 PP2/EP4 schedule."""

import torch
import torch.distributed as dist
from contextlib import nullcontext
from qwen_edp2 import Pair
from qwen_runtime import VERIFY_WARMUP
from types import FunctionType, MethodType


def verified_chunk(pair, x, reduce, group):
    tile = pair.limit * 524288
    shard = x.numel() // 2
    lane = pair.rank // 4
    # Only used during the first AG and RS. Use a bounded buffer and verify
    # the production write in the original bucket against an independent oracle.
    x0, x1 = x.view(-1).chunk(2)
    total = 0
    for offset in range(0, shard, tile):
        n = min(shard - offset, tile)
        both = [t.narrow(0, offset, n) for t in (x0, x1)]
        if reduce:
            args = torch.cat(both)
            oracle = torch.empty_like(both[0])
            dist.reduce_scatter_tensor(oracle, args, group=group)
            want = oracle
        else:
            args = both[lane]
            oracle = x.new_empty(n * 2)
            dist.all_gather_into_tensor(oracle, args, group=group)
            want = oracle.chunk(2)[1 - lane]
        pair.move(both[lane ^ int(reduce)], both[1 - lane ^ int(reduce)], reduce, pair.limit, pair.blocks)
        got = both[lane if reduce else 1 - lane]
        if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
            raise RuntimeError('EDP2 live comparison disagrees with MCCL')
        total += got.numel() * 2
        del args, oracle, want
    return total


def install(optimizer, rank):
    from megatron.core import parallel_state

    chain = optimizer.chained_optimizers
    model = chain[0].model_chunks[0]
    (group, ) = model.expert_parallel_bucket_groups
    cfg = group.ddp_config
    (b, ) = group.buckets
    comm = group.intra_distributed_optimizer_instance_group
    dp = parallel_state.get_data_parallel_group(with_context_parallel=True)
    first = rank - rank % 8
    if not (len(chain) == 2 and chain[1].model_chunks[0] is model and dist.get_world_size() == 16
            and dist.get_process_group_ranks(dp) == list(range(first, first + 8))
            and dist.get_process_group_ranks(comm) == [first + rank % 4, first + rank % 4 + 4]
            and group.intra_distributed_optimizer_instance_rank == rank % 8 // 4 and not cfg.overlap_grad_reduce
            and not cfg.overlap_param_gather and cfg.num_distributed_optimizer_instances == 1
            and cfg.use_distributed_optimizer and not cfg.average_in_collective
            and not cfg.reduce_scatter_with_fp32_accumulation):
        raise RuntimeError('Expected non-overlapping local expert SUM and AG')
    n = 1283457024 if first == 0 else 2340421632
    for t in (b.grad_data, b.param_data):
        if t.dtype != torch.bfloat16 or t.numel() != n * 2 or not t.is_contiguous() or t.data_ptr() % 16:
            raise RuntimeError('Unsupported expert bucket size or format')
    pair = Pair(dp, limit=256)
    pair.blocks = 240
    calls = [0, 0]
    checked = [0, 0]

    def call(x, y, group, async_op, reduce):
        original = b.grad_data if reduce else b.param_data
        if (group is not comm or async_op or x.data_ptr() != original.data_ptr() or x.numel() != n * 2 or y.numel() != n
                or x.dtype != torch.bfloat16 or y.dtype != x.dtype or not x.is_contiguous() or not y.is_contiguous()
                or y.data_ptr() != x.data_ptr() + 2 * n * (pair.rank // 4)):
            raise RuntimeError('Unexpected EDP2 shard')
        if VERIFY_WARMUP and not calls[reduce]:
            checked[reduce] = verified_chunk(pair, x, reduce, comm)
            print(f'EDP2_LIVE rank={rank} reduce={int(reduce)} bytes={checked[reduce]}', flush=True)
        else:
            pair.transfer(x, reduce, pair.limit, pair.blocks)
        calls[reduce] += 1

    def ag(output, input, *, group, async_op=False):
        call(output, input, group, async_op, False)

    def rs(output, input, *, op, group, async_op=False):
        if op != dist.ReduceOp.SUM:
            raise RuntimeError('Unexpected reduction')
        call(input, output, group, async_op, True)

    def single(comm_group, async_ops=False):
        if comm_group is not comm or async_ops:
            raise RuntimeError('Expected one synchronous expert bucket')
        return nullcontext()

    # Scope the two substitutions to bound methods of this group only. Keep
    # Megatron's scaling, NaN checks, copies, events and handle bookkeeping.
    originals = {}
    for attr, key, replacement in [
        ('start_param_sync', 'dist_all_gather_func', ag),
        ('start_grad_sync', 'dist_reduce_scatter_func', rs),
    ]:
        method = getattr(group, attr)
        fn = method.__func__
        # The pinned rank-one optimization delegates unchanged on every two-rank group.
        # Only unwrap this known shim, never an arbitrary decorator.
        if fn.__module__ == 'qwen_skip_rank1':
            import inspect

            if group.intra_distributed_optimizer_instance_size != 2:
                raise RuntimeError('Expected an EDP2 bucket')
            field = 'orig_param' if attr == 'start_param_sync' else 'orig_grad'
            fn = inspect.getclosurevars(fn).nonlocals[field]
        if not {key, '_coalescing_manager'} <= set(fn.__code__.co_names):
            raise RuntimeError(f'Megatron call site not recognized: {fn.__module__}.{fn.__qualname__} in {attr}')
        env = dict(fn.__globals__)
        env.update({key: replacement, '_coalescing_manager': single})
        copy = FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__)
        copy.__kwdefaults__ = fn.__kwdefaults__
        originals[attr] = method
        setattr(group, attr, MethodType(copy, group))

    def close():
        for k, v in originals.items():
            setattr(group, k, v)
        pair.close()
        print(
            f'EDP2_END rank={rank} gather={calls[0]} reduce={calls[1]} ag_checked={checked[0]} rs_checked={checked[1]}',
            flush=True,
        )

    return close
