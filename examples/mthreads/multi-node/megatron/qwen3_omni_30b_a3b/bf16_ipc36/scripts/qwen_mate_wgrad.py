"""Use MATE for Omni expert gradients within Transformer Engine's autograd."""

import atexit
import ctypes
import os
import torch
import triton
import triton.language as tl
from collections import Counter
from functools import cache, wraps

_PROJECTIONS = {(1536, 2048): 'fc1', (2048, 768): 'fc2'}
_EXPERTS = 32


@triton.jit
def _reverse_expert_copy(src, dst, size: tl.constexpr, experts: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(1)
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(src + (experts - 1 - expert) * size + offsets, offsets < size, 0)
    tl.store(dst + expert * size + offsets, values, offsets < size)


def reverse_expert_copy(dst, src):
    size = src.shape[1] * src.shape[2]
    _reverse_expert_copy[(triton.cdiv(size, 1024), _EXPERTS)](src, dst, size, _EXPERTS, 1024)


@triton.jit
def _swap_expert_pairs(buffer, size: tl.constexpr, experts: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(1)
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    left = buffer + expert * size + offsets
    right = buffer + (experts - 1 - expert) * size + offsets
    a = tl.load(left, offsets < size, 0)
    b = tl.load(right, offsets < size, 0)
    tl.store(left, b, offsets < size)
    tl.store(right, a, offsets < size)


def _reverse_experts_inplace(storage):
    size = storage.shape[1] * storage.shape[2]
    _swap_expert_pairs[(triton.cdiv(size, 1024), storage.shape[0] // 2)](
        storage,
        size,
        storage.shape[0],
        1024,
    )


class _DeferredExpertOrder:
    """Keep gradients in logical order until Megatron synchronizes its physical buffers."""

    def __init__(self, counts):
        self.counts = counts
        self.active = False
        self.pending = {}
        self.disabled = set()

    def begin(self, ddp):
        self.pending.clear()
        self.disabled.clear()
        self.active = (
            not ddp.ddp_config.overlap_grad_reduce
            and getattr(ddp.config, 'virtual_pipeline_model_parallel_size', None) is None
            and getattr(ddp.config, 'cuda_graph_impl', 'none') == 'none'
        )

    def restore_one(self, key):
        pending = self.pending.pop(key, None)
        if pending is not None:
            _reverse_experts_inplace(pending)
            self.counts['restored_expert_buffers'] += 1

    def fallback(self, key):
        if self.active:
            self.restore_one(key)
            self.disabled.add(key)

    def use(self, key, storage):
        if not self.active or key in self.disabled:
            return False
        self.pending[key] = storage
        return True

    def finish(self):
        for key in tuple(self.pending):
            self.restore_one(key)
        self.active = False


def _defer_expert_order(counts):
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel

    order = _DeferredExpertOrder(counts)
    ddp = DistributedDataParallel
    zero_grad_buffer = ddp.zero_grad_buffer

    @wraps(zero_grad_buffer)
    def zero(self, *args, **kwargs):
        result = zero_grad_buffer(self, *args, **kwargs)
        order.begin(self)
        return result

    def restore_before_sync(sync):
        @wraps(sync)
        def run(self, *args, **kwargs):
            order.finish()
            return sync(self, *args, **kwargs)

        return run

    ddp.zero_grad_buffer = zero
    ddp.start_grad_sync = restore_before_sync(ddp.start_grad_sync)
    ddp.finish_grad_sync = restore_before_sync(ddp.finish_grad_sync)
    return order


def _adjacent(shards):
    first = shards[0]
    storage = first.untyped_storage().data_ptr()
    offset = first.storage_offset()
    for shard in shards:
        if (
            not shard.is_contiguous()
            or shard.dtype != first.dtype
            or shard.device != first.device
            or shard.untyped_storage().data_ptr() != storage
            or shard.storage_offset() != offset
        ):
            return False
        offset += shard.numel()
    return True


@cache
def musa_driver():
    driver = ctypes.CDLL('libmusa.so.1')
    driver.muCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    driver.muCtxSetCurrent.argtypes = [ctypes.c_void_p]
    return driver


def current_context():
    context = ctypes.c_void_p()
    status = musa_driver().muCtxGetCurrent(ctypes.byref(context))
    if status:
        raise RuntimeError(f'muCtxGetCurrent failed with status {status}')
    return context.value


def attach_context(context):
    # Initialize the driver context on the engine's worker for this GPU. Later
    # ATen work on the same worker may still need it.
    active = current_context()
    if active == context:
        return
    if active is not None:
        raise RuntimeError('MATE autograd worker already has a different MUSA context')
    status = musa_driver().muCtxSetCurrent(context)
    if status:
        raise RuntimeError(f'muCtxSetCurrent failed with status {status}')


def install(*, wgrad=True, dgrad=False):
    counts = Counter()
    if not (wgrad or dgrad):
        return counts
    label = 'QWEN_MATE_GRADS' if dgrad else 'QWEN_MATE_WGRAD'
    atexit.register(lambda: print(f'{label} rank={os.environ["RANK"]} counts={dict(counts)}', flush=True))

    from mate.gemm import ragged_k_moe_gemm_16bit, ragged_m_moe_gemm_16bit
    from transformer_engine.pytorch.cpp_extensions import gemm
    from transformer_engine.pytorch.module import grouped_linear

    # Only change traversal order at DDP buffer construction, after checkpoint load.
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel as DDP

    orig_init = DDP.__init__

    @wraps(orig_init)
    def order_init(self, *args, **kwargs):
        module = kwargs.get('module', args[2] if len(args) > 2 else None)
        if not isinstance(module, torch.nn.Module):
            raise RuntimeError('DDP module argument not found')
        names = [f'weight{i}' for i in range(_EXPERTS)]
        changed = 0
        for layer in module.modules():
            params = layer._parameters
            if not all(n in params for n in names):
                continue
            if tuple(params['weight0'].shape) not in _PROJECTIONS:
                continue
            if [n for n in params if n in names] != names:
                raise RuntimeError('Unexpected expert order')
            saved = {n: params[n] for n in names}
            for n in reversed(names):
                params[n] = params.pop(n)
            assert all(params[n] is saved[n] for n in names)
            changed += 1
        print(f'ORDER36 rank={os.environ["RANK"]} reordered={changed}', flush=True)
        if changed not in (36, 60):
            raise RuntimeError('unexpected expert projection count')
        return orig_init(self, *args, **kwargs)

    DDP.__init__ = order_init
    original_gemm = grouped_linear.general_grouped_gemm
    deferred = _defer_expert_order(counts) if wgrad and os.environ.get('QWEN_MATE_DEFER_WGRAD_ORDER') == '1' else None
    context = None

    def project_input_gradient(weights, activations, out, args, options):
        rows = options.get('m_splits')
        if (
            len(args) != 2
            or args[1] != torch.bfloat16
            or any(q is not None for q in (args[0] or ()))
            or not options.get('single_output')
            or any(options.get(name) for name in ('use_bias', 'gelu', 'D_dtype', 'accumulate'))
            or not isinstance(out, (tuple, list))
            or len(out) != 1
            or len(weights) != _EXPERTS
            or len(activations) != _EXPERTS
            or not isinstance(rows, (tuple, list))
            or len(rows) != _EXPERTS
            or not any(rows)
            or context is None
        ):
            return False
        shape = tuple(weights[0].shape)
        projection = _PROJECTIONS.get(shape)
        if projection is None:
            return False
        input_width, width = shape
        destination = out[0]
        reverse = weights[0].storage_offset() > weights[-1].storage_offset()
        slots = weights[::-1] if reverse else weights
        if (
            destination.device.type != 'musa'
            or any(
                t.device != destination.device or t.dtype != torch.bfloat16
                for t in (weights[0], activations[0], destination)
            )
            or destination.shape != (sum(rows), width)
            or not destination.is_contiguous()
            or any(tuple(p.shape) != shape for p in weights)
            or not _adjacent(slots)
            or any(t.shape != (n, input_width) for t, n in zip(activations, rows, strict=True))
            or not _adjacent(activations)
        ):
            return False
        attach_context(context)
        storage = slots[0].detach().as_strided((_EXPERTS, *shape), (slots[0].numel(), shape[1], 1))
        packed = torch.empty_like(storage) if reverse else storage
        if reverse:
            reverse_expert_copy(packed, storage)
            counts[f'mate_dgrad_reverse_copy_{projection}'] += 1
        tokens = activations[0].as_strided((destination.shape[0], input_width), (input_width, 1))
        splits = torch.tensor(rows, dtype=torch.int32, device=tokens.device)
        ragged_m_moe_gemm_16bit(
            tokens, packed, splits, destination, gemm_mode='per_expert', major_b_mode='N', backend='mubin'
        )
        if not counts[f'mate_dgrad_{projection}']:
            print(f'QWEN_MATE_PROJECT rank={os.environ["RANK"]} direction=dgrad projection={projection}', flush=True)
        counts[f'mate_dgrad_{projection}'] += 1
        return True

    @wraps(original_gemm)
    def expert_gemm(hidden, dy, out, *args, **kwargs):
        nonlocal context
        layout = kwargs.get('layout')
        if not kwargs.get('grad'):
            result = original_gemm(hidden, dy, out, *args, **kwargs)
            if dgrad and context is None and len(hidden) == _EXPERTS and hidden[0].device.type == 'musa':
                context = current_context()
            return result
        if dgrad and layout == 'NN':
            if not project_input_gradient(hidden, dy, out, args, kwargs):
                counts['te_dgrad_fallback'] += 1
                return original_gemm(hidden, dy, out, *args, **kwargs)
            empty = gemm._empty_tensor()
            return out, [empty] * _EXPERTS, [empty] * _EXPERTS

        if not wgrad or args or layout != 'NT' or not isinstance(out, (tuple, list)) or len(out) != _EXPERTS:
            return original_gemm(hidden, dy, out, *args, **kwargs)
        shape = tuple(out[0].shape)
        projection = _PROJECTIONS.get(shape)
        rows = kwargs.get('m_splits')
        key = out[0].data_ptr() if deferred is not None else None
        reverse = out[0].storage_offset() > out[-1].storage_offset()
        slots = out[::-1] if reverse else out
        if (
            projection is None
            or not isinstance(rows, (tuple, list))
            or len(rows) != _EXPERTS
            or len(hidden) != _EXPERTS
            or len(dy) != _EXPERTS
            or not any(rows)
            or any(kwargs.get(name) for name in ('use_bias', 'gelu', 'single_output', 'D_dtype'))
            or out[0].dtype not in (torch.bfloat16, torch.float32)
            or out[0].device.type != 'musa'
            or any(tuple(p.shape) != shape for p in out)
            or not _adjacent(slots)
            or hidden[0].dtype != torch.bfloat16
            or dy[0].dtype != torch.bfloat16
            or hidden[0].device != out[0].device
            or dy[0].device != out[0].device
            or any(
                x.shape != (n, shape[1]) or y.shape != (n, shape[0]) for x, y, n in zip(hidden, dy, rows, strict=True)
            )
            or not _adjacent(hidden)
            or not _adjacent(dy)
        ):
            counts['te_fallback'] += 1
            if deferred is not None:
                deferred.fallback(key)
            return original_gemm(hidden, dy, out, *args, **kwargs)
        token_count = sum(rows)
        x = hidden[0].as_strided((token_count, shape[1]), (shape[1], 1))
        y = dy[0].as_strided((token_count, shape[0]), (shape[0], 1))
        storage = slots[0].as_strided((_EXPERTS, *shape), (slots[0].numel(), shape[1], 1))
        # Megatron commonly stores this list in reverse expert order. Preserve its mapping
        # and seed the MATE scratch buffer with the same BF16 values before fused accumulation.
        deferred_copy = reverse and deferred is not None and deferred.use(key, storage)
        copy_order = reverse and not deferred_copy
        destination = torch.empty_like(storage) if copy_order else storage
        if kwargs.get('accumulate', False):
            if copy_order:
                reverse_expert_copy(destination, storage)
        else:
            destination.zero_()
        splits = torch.tensor(rows, dtype=torch.int32, device=x.device)
        ragged_k_moe_gemm_16bit(y, x, splits, destination)
        if copy_order:
            reverse_expert_copy(storage, destination)
            counts['mate_reverse_copy_' + projection] += 1
        if deferred_copy:
            counts['mate_deferred_order_' + projection] += 1
        counts['mate_' + projection] += 1
        empty = gemm._empty_tensor()
        return out, [empty] * _EXPERTS, [empty] * _EXPERTS

    grouped_linear.general_grouped_gemm = expert_gemm
    install_fast36()
    return counts


def install_fast36():
    from transformer_engine.pytorch.module import grouped_linear as gl
    from mate.gemm import ragged_m_moe_gemm_16bit as gm, ragged_k_moe_gemm_16bit as gk

    previous = gl.general_grouped_gemm

    def fast_fwd(weights, inputs, outputs, *args, **kw):
        if (
            not kw.get('single_output')
            or kw.get('use_bias')
            or kw.get('grad')
            or len(weights) != 32
            or len(outputs) != 1
            or outputs[0].dtype != torch.bfloat16
        ):
            return previous(weights, inputs, outputs, *args, **kw)
        rows = tuple(kw['m_splits'])
        sh = tuple(weights[0].shape)
        splits = _rows36.get(rows)
        if sh not in _PROJECTIONS or splits is None or not _adjacent(weights) or not _adjacent(inputs):
            count['forward_skip'] += 1
            return previous(weights, inputs, outputs, *args, **kw)
        a, b = sh
        w = weights[0].detach().as_strided((32, a, b), (a * b, b, 1))
        x = inputs[0].as_strided((sum(rows), b), (b, 1))
        out = outputs[0]
        assert x.dtype == w.dtype == torch.bfloat16 and out.is_contiguous() and out.shape == (sum(rows), a)
        label = _PROJECTIONS[sh]
        index = count['direct_' + label]
        audit = index < (18 if int(os.environ['RANK']) < 8 else 30)
        if audit:
            previous(weights, inputs, outputs, *args, **kw)
            ref = out.clone()
        gm(x, w, splits, out, gemm_mode='per_expert', major_b_mode='K', backend='mubin')
        count['direct_' + label] += 1
        if audit:
            sq = den = mx = neq = 0
            for u, v in zip(out.split(8192), ref.split(8192)):
                diff = u.float() - v.float()
                sq += diff.square().sum().item()
                den += v.float().square().sum().item()
                mx = max(mx, diff.abs().max().item())
                neq += diff.count_nonzero().item()
                del diff
            rel = (sq / max(den, 1.0e-30)) ** 0.5
            print(
                f'FIX36 rank={os.environ["RANK"]} p={label} idx={index} n={out.numel()} neq={neq} rel={rel} max={mx}',
                flush=True,
            )
            assert rel < 1.0e-3, (label, index, rel)

    gl.general_grouped_gemm = fast_fwd
    old = gl._GroupedLinear.backward
    count = Counter()
    atexit.register(lambda: print(f'FAST36 rank={os.environ.get("RANK")} counts={dict(count)}', flush=True))
    global _link90
    _link90 = []
    counts90 = [0, 0, 0, 0, 0]
    atexit.register(
        lambda: print(f'SOURCE90 rank={os.environ["RANK"]} hits={counts90} live={len(_link90)}', flush=True)
    )
    fwd = gl._GroupedLinear.forward

    def forward(ctx, inp, meta, *params):
        out = fwd(ctx, inp, meta, *params)
        if ctx is not None and inp.device.type == 'musa' and ctx.num_gemms == 32:
            ctx.fast36_context = current_context()
            if _link90:
                y, c, addr, n = _link90.pop()
                assert (
                    inp.data_ptr() == addr
                    and inp.shape == (n, 2048)
                    and inp.is_contiguous()
                    and inp.dtype == torch.bfloat16
                )
                saved = ctx.to_save
                if not counts90[0]:
                    print(
                        'SHAPE90',
                        len(saved),
                        [tuple(z.shape) if z is not None else None for z in saved[:34]],
                        flush=True,
                    )
                assert len(saved) >= 64 and all(
                    z.shape == (m, 2048) and z.untyped_storage().data_ptr() == inp.untyped_storage().data_ptr()
                    for z, m in zip(saved[:32], ctx.m_splits)
                    if m
                )
                assert all(
                    z is None or z.untyped_storage().data_ptr() != inp.untyped_storage().data_ptr() for z in saved[32:]
                )
                ctx.n90 = n
                ctx.audit90 = counts90[0] < 10
                ctx.save_for_backward(y, c, inp.detach().cpu() if ctx.audit90 else None, *saved[32:])
                counts90[0] += 1
                counts90[3] += inp.numel() * 2
                counts90[4] += y.numel() * 2
        return out

    def backward(ctx, dy):
        if (
            not getattr(ctx, 'fast36_context', None)
            or dy.dtype != torch.bfloat16
            or ctx.fp8
            or ctx.debug
            or ctx.cpu_offloading
            or ctx.use_bias
            or not ctx.fuse_wgrad_accumulation
            or not ctx.weights_requires_grad
            or not ctx.requires_dgrad
            or ctx.save_original_input
            or (ctx.wgrad_store is not None and ctx.wgrad_store.delay_wgrad_compute())
        ):
            count['fallback'] += 1
            return old(ctx, dy)
        attach_context(ctx.fast36_context)
        if hasattr(ctx, 'n90'):
            from qwen_permute_reuse import push65

            base90, map90, ref90, *rest90 = ctx.saved_tensors
            expanded90 = base90.new_empty((ctx.n90, 2048))
            push65[(131072,)](base90, map90, expanded90, 1024, num_warps=4)
            if ctx.audit90:
                assert torch.equal(expanded90.cpu().view(torch.int16), ref90.view(torch.int16))
                counts90[2] += 1
            counts90[1] += 1
            saved = gl.restore_from_saved(ctx.tensor_objects, (*expanded90.split(ctx.m_splits), *rest90))
            del base90, map90, ref90, rest90
        else:
            saved = gl.restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)
        xs, ws, orig = saved[:32], saved[32:64], saved[64:96]
        grads = [fn() for fn in ctx.main_grad_funcs]
        a, b = ws[0].shape
        assert (a, b) in _PROJECTIONS and all(t.dtype == torch.bfloat16 for t in (xs[0], ws[0], grads[0]))
        assert _adjacent(xs) and _adjacent(ws) and _adjacent(grads)
        y = dy.contiguous().view(-1, a)
        n = y.shape[0]
        assert n == sum(ctx.m_splits)
        x = xs[0].as_strided((n, b), (b, 1))
        w = ws[0].detach().as_strided((32, a, b), (a * b, b, 1))
        dw = grads[0].as_strided((32, a, b), (a * b, b, 1))
        key = tuple(ctx.m_splits)
        splits = _rows36.get(key)
        if splits is None or splits.device != y.device:
            count['miss36'] += 1
            splits = torch.tensor(key, dtype=torch.int32, device=y.device)
        else:
            count['reuse36'] += 1
            if count['reuse36'] <= 64:
                assert tuple(splits.tolist()) == key
        dx = torch.empty_like(x)
        gm(y, w, splits, dx, gemm_mode='per_expert', major_b_mode='N', backend='mubin')
        if ctx.is_first_microbatch or getattr(ws[0], 'overwrite_main_grad', False):
            dw.zero_()
        gk(y, x, splits, dw)
        result = []
        for param, grad in zip(orig, grads):
            param.main_grad = grad
            if hasattr(param, 'grad_added_to_main_grad'):
                param.grad_added_to_main_grad = True
                result.append(
                    gl.get_dummy_wgrad(list(grad.shape), param.dtype, zero=True)
                    if getattr(param, 'zero_out_wgrad', False)
                    else gl.get_dummy_wgrad(list(grad.shape), param.dtype)
                )
            else:
                result.append(None)
        count[_PROJECTIONS[(a, b)]] += 1
        return (dx.view(ctx.inp_shape), None, *result, *([None] * 32))

    gl._GroupedLinear.forward = staticmethod(forward)
    gl._GroupedLinear.backward = staticmethod(backward)
    return old, backward


from collections import OrderedDict

_rows36 = OrderedDict()


def publish36(key, device_rows):
    _rows36[key] = device_rows
    _rows36.move_to_end(key)
    if len(_rows36) > 128:
        _rows36.popitem(last=False)
