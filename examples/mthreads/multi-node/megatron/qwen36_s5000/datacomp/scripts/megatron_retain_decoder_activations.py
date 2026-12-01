"""Keep selected layer activations while preserving Megatron's checkpoint path."""

from collections import Counter
from contextvars import ContextVar
from functools import wraps


def retain_decoder_activations(trainer, layer_numbers):
    from megatron.core import tensor_parallel
    from megatron.core.transformer.transformer_block import TransformerBlock

    blocks = [module for model in trainer.unwrapped_models for module in model.modules()
              if isinstance(module, TransformerBlock)]
    if len(blocks) != 1:
        raise ValueError("Expected a single TransformerBlock for activation retention.")
    block, = blocks
    config = block.config
    if (
        (config.tensor_model_parallel_size, config.pipeline_model_parallel_size, config.context_parallel_size)
        != (1, 1, 1)
        or config.recompute_granularity != "full" or config.recompute_method != "uniform"
        or config.recompute_num_layers != 1 or config.distribute_saved_activations
        or config.fp8 or config.fp4 or not config.bf16
    ):
        raise ValueError("Activation retention requires TP1/PP1/CP1 BF16 full-uniform layer checkpoints.")
    layers = tuple(layer.layer_number for layer in block.layers)
    retained = set(layer_numbers)
    if layers != tuple(range(1, 41)) or not retained or not retained <= set(layers):
        raise ValueError("Activation retention expects the complete 40-layer Qwen3.6 decoder.")

    counts = Counter()
    active_layers = ContextVar("decoder_checkpoint_layers", default=None)
    original_checkpoint = tensor_parallel.checkpoint
    original_forward = block._checkpointed_forward

    @wraps(original_checkpoint)
    def checkpoint(function, distribute_saved_activations, *args):
        layer_iterator = active_layers.get()
        if layer_iterator is None:
            return original_checkpoint(function, distribute_saved_activations, *args)
        layer = next(layer_iterator, None)
        if layer is None:
            raise RuntimeError("Megatron executed more checkpoints than decoder layers.")
        # Calls made inside a layer keep the framework's normal checkpoint behavior.
        state = active_layers.set(None)
        try:
            if layer in retained:
                counts[layer] += 1
                return function(*args)
            return original_checkpoint(function, distribute_saved_activations, *args)
        finally:
            active_layers.reset(state)

    @wraps(original_forward)
    def forward(*args, **kwargs):
        layer_iterator = iter(layers)
        state = active_layers.set(layer_iterator)
        try:
            result = original_forward(*args, **kwargs)
            if next(layer_iterator, None) is not None:
                raise RuntimeError("Megatron executed fewer checkpoints than decoder layers.")
            return result
        finally:
            active_layers.reset(state)

    tensor_parallel.checkpoint = checkpoint
    block._checkpointed_forward = forward

    def restore():
        tensor_parallel.checkpoint = original_checkpoint
        block._checkpointed_forward = original_forward

    return counts, restore
