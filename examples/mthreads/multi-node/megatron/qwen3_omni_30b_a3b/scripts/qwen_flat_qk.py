"""Keep the native Omni Q/K RMSNorm forward and write its gradients directly into dQKV."""
import atexit
import os
import torch
import triton
import triton.language as tl
from collections import Counter
from functools import wraps


@triton.jit
def _qk_grad(x, gamma, inv_rms, grad, packed_grad, partials, rows, BATCH: tl.constexpr, HEADS: tl.constexpr,
             SS: tl.constexpr, SB: tl.constexpr, SH: tl.constexpr, SD: tl.constexpr, BLOCK: tl.constexpr):
    # Each of four groups stores eight Q heads followed by one K and one V head.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 128)
    token, head = row // HEADS, row % HEADS
    if HEADS == 32:
        offset = (head // 8) * 1280 + (head % 8) * 128
    else:
        offset = head * 1280 + 1024
    dst = (token * 5120 + offset)[:, None] + col[None, :]
    upstream = ((token // BATCH) * SS + (token % BATCH) * SB + head * SH)[:, None] + col[None, :] * SD
    valid = row[:, None] < rows
    inp = tl.load(x + row[:, None] * 128 + col[None, :], valid, 0).to(tl.float32)
    dy = tl.load(grad + upstream, valid, 0).to(tl.float32)
    w = tl.load(gamma + col).to(tl.float32)
    inv = tl.load(inv_rms + row, row < rows, 0).to(tl.float32)
    norm = inp * inv[:, None]
    scaled = dy * w[None, :]
    dot = tl.sum(norm * scaled, axis=1) * (1. / 128)
    dx = (scaled - norm * dot[:, None]) * inv[:, None]
    tl.store(packed_grad + dst, dx.to(tl.bfloat16, fp_downcast_rounding='rtne'), valid)
    tl.store(partials + tl.program_id(0) * 128 + col, tl.sum(dy * norm, axis=0))


def _normalize(x, weight, eps):
    from transformer_engine.pytorch.constants import TE_DType
    from transformer_engine_torch import rmsnorm_fwd

    out, _, inv = rmsnorm_fwd(x, weight, eps, None, None, TE_DType[x.dtype], 0, False)
    return out, inv


def _project_qkv(packed, wq, wk, eps):
    if (os.environ.get('QWEN_PREPACK') == '1' and os.environ.get('QWEN_ATTENTION_BHSD') == '1'
            and os.environ.get('QWEN_MROPE_BATCH_FIRST') == '1' and packed.is_contiguous()
            and packed.shape == (8192, 2, 5120) and packed.dtype == torch.bfloat16):
        from qwen_prepack import run
        return run(packed, wq, wk, eps, _original_qkv)
    return _original_qkv(packed, wq, wk, eps)


def _original_qkv(packed, wq, wk, eps):
    seq, batch, _ = packed.shape
    q, k, v = packed.view(seq, batch, 4, 1280).split((1024, 128, 128), dim=-1)
    q = q.reshape(-1, 128).contiguous()
    k = k.reshape(-1, 128).contiguous()
    out_q, iq = _normalize(q, wq, eps)
    out_k, ik = _normalize(k, wk, eps)
    # Keeping even one narrow view of V would retain the entire 160 MiB projection.
    saved = (q, k, wq, wk, iq, ik)
    # Match the K strides expected by TE's disjoint Q/K/V layout check.
    if os.environ.get('QWEN_ATTENTION_BHSD') == '1' and os.environ.get('QWEN_MROPE_BATCH_FIRST') == '1':
        v = v.permute(1, 2, 0, 3).contiguous().permute(2, 0, 1, 3)
    elif os.environ.get('QWEN_MROPE_BATCH_FIRST') == '1':
        v = v.transpose(0, 1).contiguous().transpose(0, 1)
    else:
        v = v.contiguous()
    return (out_q.view(seq, batch, 32, 128), out_k.view(seq, batch, 4, 128), v), saved


class FlatQKNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, packed, wq, wk, eps):
        values, saved = _project_qkv(packed, wq, wk, eps)
        ctx.save_for_backward(*saved)
        ctx.shape = packed.shape
        return values

    @staticmethod
    def backward(ctx, dq, dk, dv):
        q, k, wq, wk, iq, ik = ctx.saved_tensors
        seq, batch, _ = ctx.shape
        dx = q.new_empty(ctx.shape)
        dw = []
        block = 32
        for heads, x, weight, inv, dy in ((32, q, wq, iq, dq), (4, k, wk, ik, dk)):
            rows = seq * batch * heads
            grid = triton.cdiv(rows, block)
            parts = x.new_empty((grid, 128), dtype=torch.float32)
            _qk_grad[(grid, )](
                x, weight, inv, dy, dx, parts, rows, batch, heads, *dy.stride(), block, enable_fp_fusion=False)
            dw.append(parts.sum(0).to(weight.dtype))
        dx.view(seq, batch, 4, 1280)[..., 1152:].copy_(dv)
        return dx, *dw, None


def _supported_norm(norm, cls):
    return (type(norm) is cls and not norm.zero_centered_gamma and norm.eps == 1e-6 and norm.weight.shape == (128, )
            and norm.weight.dtype == torch.bfloat16 and norm.weight.is_contiguous() and not norm._forward_pre_hooks
            and not norm._forward_hooks and not norm._backward_hooks and not norm._backward_pre_hooks)


def install():
    from megatron.core.transformer.attention import SelfAttention
    from transformer_engine.pytorch import RMSNorm

    original = SelfAttention.get_query_key_value_tensors
    if getattr(original, '_qwen_flat_qk', False):
        return
    uses = Counter()
    rotate = None
    if os.environ.get('QWEN_PACKED_ROTARY') == '1':
        from qwen_qk_rotate import install_rotary

        rotate = install_rotary(SelfAttention, uses)

    rank = os.environ.get('RANK', '?')

    @wraps(original)
    def project(self, hidden_states, key_value_states=None, output_gate=False, split_qkv=True):
        if (not self.training or key_value_states is not None or output_gate or not split_qkv or self.world_size != 1
                or self.config.test_mode or self.config.fp8 or getattr(self.config, 'fp4', False)
                or hidden_states.device.type != 'musa' or hidden_states.dtype != torch.bfloat16
                or hidden_states.shape != (8192, 2, 2048) or self.num_attention_heads_per_partition != 32
                or self.num_query_groups_per_partition != 4 or self.hidden_size_per_attention_head != 128
                or not _supported_norm(self.q_layernorm, RMSNorm) or not _supported_norm(self.k_layernorm, RMSNorm)):
            uses['fallback'] += 1
            return original(self, hidden_states, key_value_states, output_gate, split_qkv)
        # Keep Megatron's projection and module callbacks. Stop before splitting and normalization.
        mixed, sizes = original(self, hidden_states, key_value_states, False, False)
        if list(sizes) != [1024, 128, 128] or mixed.shape != (8192, 2, 4, 1280) or mixed.dtype != torch.bfloat16:
            raise RuntimeError(f'Unexpected Omni projection {mixed.shape}, {mixed.dtype}, split widths {sizes}')
        uses['flat'] += 1
        if uses['flat'] == 1:
            print(f'QWEN_FLAT_QK_BACKWARD rank={rank} active', flush=True)
        packed = mixed.reshape(8192, 2, 5120).contiguous()
        if rotate is not None:
            result = rotate(self, packed)
            if result is not None:
                return result
        return FlatQKNorm.apply(packed, self.q_layernorm.weight, self.k_layernorm.weight, self.q_layernorm.eps)

    project._qwen_flat_qk = True
    SelfAttention.get_query_key_value_tensors = project
    atexit.register(lambda: print(f'QWEN_FLAT_QK_BACKWARD rank={rank} counts={dict(uses)}', flush=True))
