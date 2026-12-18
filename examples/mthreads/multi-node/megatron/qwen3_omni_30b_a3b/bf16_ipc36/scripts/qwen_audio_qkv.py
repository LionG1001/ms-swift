"""Use the packed variable-length FlashAttention entry for Omni audio training."""

import atexit
import os
import torch
from functools import wraps
from torch import nn
from torch.nn import functional as F


def install():
    from flash_attn import flash_attn_varlen_qkvpacked_func
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioAttention

    original = Qwen3OmniMoeAudioAttention.forward
    calls = 0
    fallbacks = 0
    rank = os.environ.get('RANK', '?')

    @wraps(original)
    def forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
        nonlocal calls, fallbacks
        projections = (self.q_proj, self.k_proj, self.v_proj)
        if (
            not self.training
            or kwargs
            or self.attention_dropout != 0
            or self.config._attn_implementation != 'flash_attention_2'
            or hidden_states.device.type != 'musa'
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or hidden_states.shape[-1] != 1280
            or (self.num_heads, self.head_dim) != (20, 64)
            or not isinstance(max_seqlen, int)
            or max_seqlen <= 0
            or cu_seqlens.dtype != torch.int32
            or cu_seqlens.device != hidden_states.device
            or any(
                type(proj) is not nn.Linear
                or proj.bias is None
                or proj.weight.dtype != torch.bfloat16
                or proj.bias.dtype != torch.bfloat16
                or proj._forward_pre_hooks
                or proj._forward_hooks
                or proj._backward_pre_hooks
                or proj._backward_hooks
                for proj in projections
            )
        ):
            fallbacks += 1
            return original(self, hidden_states, cu_seqlens, max_seqlen=max_seqlen, **kwargs)

        weight = torch.cat([proj.weight for proj in projections])
        bias = torch.cat([proj.bias for proj in projections])
        qkv = F.linear(hidden_states, weight, bias).view(-1, 3, self.num_heads, self.head_dim)
        output = flash_attn_varlen_qkvpacked_func(
            qkv, cu_seqlens, max_seqlen, softmax_scale=self.scaling, causal=False
        )
        calls += 1
        return self.out_proj(output.reshape(-1, hidden_states.shape[-1]))

    Qwen3OmniMoeAudioAttention.forward = forward
    atexit.register(
        lambda: print(f'QWEN_AUDIO_PACKED_QKV rank={rank} calls={calls} fallbacks={fallbacks}', flush=True)
    )
