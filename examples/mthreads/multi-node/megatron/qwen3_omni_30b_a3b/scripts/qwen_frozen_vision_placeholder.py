"""Reuse Omni's constant blank-image result for an unchanged frozen vision tower."""
import atexit
import os
import torch
from collections import Counter
from functools import wraps
from weakref import WeakKeyDictionary


def signature(visual, device):
    if torch.is_inference_mode_enabled():
        return None
    hooks = torch.nn.modules.module
    if any(
            getattr(hooks, name, {}) for name in ('_global_forward_hooks', '_global_forward_pre_hooks',
                                                  '_global_backward_hooks', '_global_backward_pre_hooks')):
        return None
    for module in visual.modules():
        # HF can mark the internal dummy patch embedding as requiring a gradient.
        # It has no edge to a caller-provided input or a trainable vision parameter.
        if any(
                getattr(hook, '__module__', '') != 'transformers.modeling_utils' or getattr(hook, '__qualname__', '') !=
                'PreTrainedModel.enable_input_require_grads.<locals>.make_inputs_require_grads'
                for hook in module._forward_hooks.values()):
            return None
        if (module._forward_pre_hooks or module._backward_pre_hooks or module._backward_hooks
                or getattr(module, 'attention_dropout', 0) or isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                or (isinstance(module, torch.nn.Dropout) and module.training and module.p)):
            return None
    tensors = []
    for group, expected in ((visual.parameters(), device), (visual.buffers(), device)):
        for tensor in group:
            if tensor.requires_grad or tensor.device != expected or torch.is_inference(tensor):
                return None
            tensors.append((id(tensor), tensor._version, tensor.data_ptr(), tensor.dtype))
    return (tuple(tensors), visual.training, device, torch.is_autocast_enabled(device.type),
            torch.get_autocast_dtype(device.type))


class ConstantVisual:

    def __init__(self, visual, result):
        self.visual = visual
        self.dtype = visual.dtype
        self.result = result

    def __call__(self, pixels, *, grid_thw):
        if self.result is None:
            native = self.visual(pixels, grid_thw=grid_thw)
            if hasattr(native, 'pooler_output'):
                self.result = (native.pooler_output, native.deepstack_features)
            else:
                self.result = native
        return self.result


def wrap(original, tower_type, bridge_type, counts):
    cache = WeakKeyDictionary()

    @wraps(original)
    def inputs(self, embeds, batch, visual, config):
        if (not isinstance(self, bridge_type) or type(visual) is not tower_type or batch.get('pixel_values') is not None
                or batch.get('pixel_values_videos') is not None):
            counts['native_input'] += 1
            return original(self, embeds, batch, visual, config)
        state = signature(visual, batch['input_ids'].device)
        if state is not None:
            cfg = config.vision_config
            state += (cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, visual.dtype)
        if state is None:
            cache.pop(visual, None)
            counts['native_state'] += 1
            return original(self, embeds, batch, visual, config)
        entry = cache.get(visual)
        hit = entry is not None and entry[0] == state
        adapter = ConstantVisual(visual, entry[1] if hit else None)
        # The bridge still constructs its placeholder, adds the same rounded scalar
        # and stacks fresh DeepStack tensors. Audio embedding and real vision inputs
        # use their original implementations.
        output = original(self, embeds, batch, adapter, config)
        if hit:
            counts['hits'] += 1
        else:
            pooled, deep = adapter.result
            counts['fills'] += 1
            cache[visual] = (state, (pooled.detach(), tuple(t.detach() for t in deep) if deep else None))
        return output

    return inputs


def install():
    from mcore_bridge.model.mm_gpts.qwen3_omni import Qwen3Omni_Vit
    from mcore_bridge.model.mm_gpts.qwen3_vl import Qwen3VL_Vit
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeVisionEncoder

    original = Qwen3VL_Vit._get_inputs_embeds
    if getattr(original, '_qwen_frozen_vision_placeholder', False):
        return
    counts = Counter()
    wrapped = wrap(original, Qwen3OmniMoeVisionEncoder, Qwen3Omni_Vit, counts)
    wrapped._qwen_frozen_vision_placeholder = True
    Qwen3VL_Vit._get_inputs_embeds = wrapped
    rank = os.environ.get('RANK', '?')
    atexit.register(lambda: print(f"QWEN_FROZEN_VISION_PLACEHOLDER rank={rank} counts={dict(counts)}", flush=True))
