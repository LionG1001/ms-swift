"""Present the expert projections in their contiguous storage order without modifying parameters."""

import atexit
import os
from collections import Counter
from functools import wraps


def install():
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from qwen_mate_wgrad import _adjacent
    from transformer_engine.pytorch.module.grouped_linear import GroupedLinear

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
            if any(tuple(w.shape) != shape for w in weights) or not _adjacent(weights[::-1]):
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

    MoELayer.forward = forward
    GroupedLinear._get_weight_tensors = weights
    atexit.register(lambda: print(f"QWEN_PHYSICAL_EP rank={os.environ['RANK']} counts={dict(counts)}", flush=True))
