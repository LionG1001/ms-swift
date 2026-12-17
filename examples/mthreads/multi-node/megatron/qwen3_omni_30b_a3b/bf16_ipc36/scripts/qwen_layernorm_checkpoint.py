"""Configure selective recomputation with the pinned Megatron bridge."""

import os
from functools import wraps


def install():
    from mcore_bridge.model.modules.transformer_layer import TransformerLayer

    original_init = TransformerLayer.__init__
    if getattr(original_init, '_qwen_no_graph_scope', False):
        return
    moe_layers = int(os.environ.get('QWEN_MOE_RECOMPUTE_LAYERS', '0'))

    @wraps(original_init)
    def init(self, config, *args, **kwargs):
        # Megatron migrated the deprecated scope in __post_init__. The bridge
        # still tests membership in that field during this constructor only.
        needs_legacy_scope = (
            config.recompute_granularity == 'selective'
            and 'layernorm' in (config.recompute_modules or ())
            and config.cuda_graph_impl == 'none'
            and not getattr(config, 'cuda_graph_modules', None)
            and hasattr(config, 'cuda_graph_scope')
            and config.cuda_graph_scope is None
        )
        if needs_legacy_scope:
            config.cuda_graph_scope = []
        try:
            original_init(self, config, *args, **kwargs)
        finally:
            if needs_legacy_scope:
                config.cuda_graph_scope = None

        if moe_layers and self.is_moe_layer and 1 <= self.layer_number <= moe_layers:
            # The bridge assigns the global layer number while building the MoE module.
            if (
                config.cuda_graph_impl != 'none'
                or config.fp8
                or config.fp4
                or not hasattr(self.mlp, 'moe_layer_recompute')
            ):
                raise RuntimeError('Selective MoE recomputation requires the pinned BF16 MoE layer')
            self.mlp.moe_layer_recompute = True
            print(f'QWEN_MOE_RECOMPUTE rank={os.environ.get("RANK", "0")} layer={self.layer_number}', flush=True)

    init._qwen_no_graph_scope = True
    TransformerLayer.__init__ = init
