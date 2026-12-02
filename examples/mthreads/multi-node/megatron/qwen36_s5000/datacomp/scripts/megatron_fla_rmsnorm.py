"""Fuse Qwen RMSNorm with the FLA layernorm implementation."""

from collections import Counter
from functools import wraps

import torch


def enable_fla_rmsnorm():
    from fla.modules.layernorm import rms_norm

    from mcore_bridge.model.gpts.qwen3_next import Qwen3NextRMSNorm

    original = Qwen3NextRMSNorm.forward
    counts = Counter()

    @wraps(original)
    def forward(module, hidden_states):
        weight = module.weight
        if (
            module.training and type(hidden_states) is torch.Tensor
            and hidden_states.device.type == "musa" and hidden_states.ndim >= 2
            and hidden_states.shape[-1] in (256, 2048) and hidden_states.numel() > 0
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and weight.device == hidden_states.device and weight.shape == (hidden_states.shape[-1],)
            and weight.is_contiguous()
        ):
            width = hidden_states.shape[-1]
            layout = "contiguous" if hidden_states.is_contiguous() else "strided"
            counts[f"fla_{width}_{layout}"] += 1
            return rms_norm(hidden_states, weight.float() + 1.0, None, eps=module.eps)
        counts["eager"] += 1
        return original(module, hidden_states)

    Qwen3NextRMSNorm.forward = forward
    return counts
