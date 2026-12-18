"""Present the expert projections in their contiguous storage order without modifying parameters."""

import atexit
import os
from collections import Counter
from contextvars import ContextVar
from functools import wraps


def _restore_small(torch, gemm, weights, inputs, output, rows, dtype, options, counts):
    """Recompute short BF16 segments with the grouped TE path used by the reference."""
    # Preserve the logical order and original physical output views.
    active = [i for i in range(31, -1, -1) if 0 < rows[i] <= 256]
    if active:
        pieces = output.split(rows)
        small_a = [weights[i] for i in active]
        small_b = [inputs[i] for i in active]
        small_d = [pieces[i] for i in active]
        sizes = [rows[i] for i in active]
        counts['small_experts'] += len(active)
        counts['small_calls'] += 1
        if len(active) == 1:
            # A singleton call can choose a different kernel. Keep a grouped call
            # with a second, independent destination that is never consumed.
            small_a.append(small_a[0])
            small_b.append(small_b[0])
            small_d.append(torch.empty_like(small_d[0]))
            sizes.append(sizes[0])
            counts['singleton'] += 1
        opts = dict(options, single_output=False, m_splits=sizes)
        gemm(small_a, small_b, small_d, [None] * len(sizes), dtype, **opts)


def install(*, split_cache=None):
    import torch
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from qwen_mate_wgrad import _adjacent
    from transformer_engine.pytorch.module import grouped_linear

    GroupedLinear = grouped_linear.GroupedLinear
    project = GroupedLinear.forward
    gemm = grouped_linear.general_grouped_gemm
    physical = ContextVar('physical_projection', default=False)

    use_mate = os.environ.get('QWEN_EXPERT_FORWARD', 'te') == 'mate'
    mode = os.environ.get('QWEN_TE_SMALL_EXPERTS', '0')
    if mode not in ('0', '1'):
        raise ValueError('QWEN_TE_SMALL_EXPERTS must be 0 or 1')
    patch_small = mode == '1'
    check_limit = int(os.environ.get('QWEN_CHECK_SMALL_EXPERTS', '0'))
    if (patch_small and not use_mate) or check_limit < 0 or (check_limit and not patch_small):
        raise ValueError('Small expert checks require MATE forward and TE small expert replay')
    if use_mate:
        from qwen_mate_wgrad import project_forward
        from transformer_engine.pytorch.cpp_extensions import gemm as te_gemm

    counts = Counter()
    original = MoELayer.forward
    checking = {}
    get_weights = GroupedLinear._get_weight_tensors

    def eligible(layer):
        dispatcher = layer.token_dispatcher
        arena = getattr(dispatcher, '_qwen_fanout', None)
        if arena is None or not arena.enabled or getattr(layer.config, 'add_bias_linear', False):
            return False
        projections = (layer.experts.linear_fc1, layer.experts.linear_fc2)
        for proj, shape in zip(projections, ((1536, 2048), (2048, 768)), strict=True):
            if not isinstance(proj, GroupedLinear) or proj.num_gemms != 32 or proj.fp8:
                return False
            weights = get_weights(proj)
            if any(tuple(w.shape) != shape or w.dtype != torch.bfloat16
                   for w in weights) or not _adjacent(weights[::-1]):
                return False
        for proj in projections:
            proj._qwen_physical = True
        return True

    from qwen_promote import make_promotion
    promote = make_promotion(patch_small, split_cache, use_mate, eligible, checking, get_weights, counts)

    if os.environ.get('QWEN_PROMOTE_WARMUP') == '1':
        MoELayer._qwen_promote_after_vote = promote

    @wraps(original)
    def forward(self, *args, **kwargs):
        dispatcher = self.token_dispatcher
        # Never change the layout during any outstanding forward or replay.
        if not hasattr(dispatcher, '_qwen_physical'):
            dispatcher._qwen_physical = eligible(self)
            counts['physical' if dispatcher._qwen_physical else 'original'] += 1
        return original(self, *args, **kwargs)

    @wraps(get_weights)
    def weights(self):
        values = get_weights(self)
        if getattr(self, '_qwen_physical', False):
            counts['weight_views'] += 1
            return values[::-1]
        return values

    @wraps(project)
    def projection(self, *args, **kwargs):
        token = physical.set(getattr(self, '_qwen_physical', False))
        try:
            return project(self, *args, **kwargs)
        finally:
            physical.reset(token)

    @wraps(gemm)
    def logical_forward(weights, inputs, out, *args, **options):
        if not physical.get() or options.get('grad'):
            return gemm(weights, inputs, out, *args, **options)
        # Keep TE's forward GEMM order while autograd saves the physical views
        # for the contiguous MATE backward. split() creates views of the final output.
        quantizers, dtype = args
        rows = options['m_splits']
        if (not options.get('single_output') or options.get('use_bias') or any(q is not None for q in quantizers)
                or dtype != torch.bfloat16 or len(rows) != 32):
            raise RuntimeError('Physical expert layout requires the BF16 bias-free grouped forward')
        # Select the experimental backend only after checking the physical layout.
        # A rejected MATE call still goes through the logical-order TE adapter.
        if use_mate and project_forward(weights, inputs, out, args, options, counts, split_cache=split_cache):
            if patch_small:
                _restore_small(torch, gemm, weights, inputs, out[0], rows, dtype, options, counts)
                idx = counts['forward_fc1'] + counts['forward_fc2']
                key = weights[0].data_ptr() if checking else None
                verify_new = checking.get(key, 0) > 0
                if idx <= check_limit or verify_new:
                    with torch.no_grad():
                        gold = torch.empty_like(out[0])
                        opts = dict(options, single_output=False, m_splits=rows[::-1])
                        gemm(weights[::-1], inputs[::-1], list(gold.split(rows))[::-1], quantizers, dtype, **opts)
                        if idx <= check_limit:
                            counts['checked'] += 1
                        if verify_new:
                            counts['promotion_checks'] += 1
                            checking[key] -= 1
                            if not checking[key]:
                                del checking[key]
                        if not torch.equal(out[0].view(torch.int16), gold.view(torch.int16)):
                            raise RuntimeError(f'BF16 expert output differs from logical TE at projection {idx}')
                        if idx == check_limit:
                            print(f"QWEN_SMALL_CHECK rank={os.environ['RANK']} checked={idx} "
                                  'mismatch=0', flush=True)
            empty = te_gemm._empty_tensor()
            return out, [empty] * 32, [empty] * 32
        dest = list(out[0].split(rows))[::-1]
        options.update(single_output=False, m_splits=rows[::-1])
        _, bias, gelu = gemm(weights[::-1], inputs[::-1], dest, quantizers, dtype, **options)
        counts['logical_forward'] += 1
        return out, bias, gelu

    grouped_linear.general_grouped_gemm = logical_forward
    GroupedLinear.forward = projection
    MoELayer.forward = forward
    GroupedLinear._get_weight_tensors = weights
    atexit.register(lambda: print(f"QWEN_PHYSICAL_EP rank={os.environ['RANK']} counts={dict(counts)}", flush=True))
