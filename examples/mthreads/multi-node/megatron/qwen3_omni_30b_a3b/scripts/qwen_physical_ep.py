"""Present the expert projections in their contiguous storage order without modifying parameters."""

import atexit
import os
from collections import Counter
from contextvars import ContextVar
from functools import wraps


def install():
    import torch
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from qwen_mate_wgrad import _adjacent
    from transformer_engine.pytorch.module import grouped_linear

    GroupedLinear = grouped_linear.GroupedLinear
    project = GroupedLinear.forward
    gemm = grouped_linear.general_grouped_gemm
    physical = ContextVar('physical_projection', default=False)

    use_mate = os.environ.get('QWEN_EXPERT_FORWARD', 'te') == 'mate'
    if use_mate:
        from qwen_mate_wgrad import project_forward
        from transformer_engine.pytorch.cpp_extensions import gemm as te_gemm

    counts = Counter()
    original = MoELayer.forward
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

    @wraps(original)
    def forward(self, *args, **kwargs):
        dispatcher = self.token_dispatcher
        # Pin one layout for the entire lifetime of a layer, including replay
        # and all outstanding microbatches. Warmup layers keep the original ABI.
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
        if use_mate and project_forward(weights, inputs, out, args, options, counts):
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
