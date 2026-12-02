"""Use TE RMSNorm for the zero-centered Qwen bridge normalization."""

from collections import Counter
from functools import wraps

import torch
from torch.autograd.function import once_differentiable


class _ZeroCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight, eps):
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.constants import TE_DType

        hidden = hidden_states.reshape(-1, weight.numel()).contiguous()
        output, _, inv_rms = tex.rmsnorm_fwd(
            hidden, weight, eps, None, None, TE_DType[hidden.dtype], 0, True,
        )
        ctx.save_for_backward(hidden, weight, inv_rms)
        return output.view(hidden_states.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        import transformer_engine_torch as tex

        hidden, weight, inv_rms = ctx.saved_tensors
        grad = grad_output.reshape(hidden.shape).contiguous()
        grad_hidden, grad_weight = tex.rmsnorm_bwd(grad, hidden, inv_rms, weight, 0, True)
        return grad_hidden.view(grad_output.shape), grad_weight, None


def enable_te_rmsnorm():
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
            counts[f"te_{width}_{layout}"] += 1
            return _ZeroCenteredRMSNorm.apply(hidden_states, weight, module.eps)
        counts["eager"] += 1
        return original(module, hidden_states)

    Qwen3NextRMSNorm.forward = forward
    return counts
