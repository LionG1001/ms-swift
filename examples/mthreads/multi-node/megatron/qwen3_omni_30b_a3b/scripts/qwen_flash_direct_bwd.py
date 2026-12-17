"""Use native BHSD gradient buffers for Omni's dense BF16 attention."""

import atexit
import os
import torch
from functools import wraps


def _supported(ctx, upstream):
    q, k, v, output, _, _ = ctx.saved_tensors
    return (q.device.type == 'musa' and q.shape == output.shape == upstream.shape == (2, 8192, 32, 128)
            and k.shape == v.shape == (2, 8192, 4, 128)
            and all(tensor.device == q.device and tensor.dtype == torch.bfloat16 and tensor.stride(-1) == 1
                    for tensor in (q, k, v, upstream)) and ctx.causal and ctx.dropout_p == 0
            and ctx.window_size in ((-1, -1), (-1, 0)) and ctx.softcap == 0 and ctx.alibi_slopes is None)


def _backward(operation, ctx, upstream):
    q, k, v, output, lse, rng = ctx.saved_tensors
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    dq, dk, dv = (torch.empty_like(tensor, memory_format=torch.contiguous_format) for tensor in (q, k, v))
    strided = os.environ.get('QWEN_ATTENTION_BHSD') == '1'
    if strided:
        if not all(a.is_contiguous() for a in (q, k, v)):
            raise RuntimeError(f"Expected head-major attention, got {q.stride()} {k.stride()} {v.stride()}")
        if not (upstream.transpose(0, 1).is_contiguous() and output.transpose(0, 1).is_contiguous()):
            raise RuntimeError(f"Unexpected output layout: {upstream.stride()} {output.stride()}")
    gradients = operation(
        upstream.transpose(1, 2) if strided else upstream.transpose(1, 2).contiguous(),
        q,
        k,
        v,
        output.transpose(1, 2) if strided else output.transpose(1, 2).contiguous(),
        lse.contiguous(),
        dq,
        dk,
        dv,
        ctx.alibi_slopes,
        ctx.dropout_p,
        ctx.softmax_scale,
        ctx.causal,
        *ctx.window_size,
        ctx.softcap,
        ctx.deterministic,
        rng,
        None,
    )
    return (*(gradient.transpose(1, 2) for gradient in gradients), *([None] * 9))


def install():
    rank = os.environ.get('RANK', '?')
    try:
        from flash_attn.backends.musa import _resolve_extension_op
        from flash_attn.flash_attn_interface import FlashAttnFunc

        native_backward = _resolve_extension_op('dense_bwd')
    except (ImportError, AttributeError, RuntimeError) as error:
        print(f"QWEN_FLASH_DIRECT_BWD rank={rank} unavailable: {error}", flush=True)
        return

    original = FlashAttnFunc.backward
    if getattr(original, '_qwen_flash_direct_bwd', False):
        return
    hits = 0

    @wraps(original)
    def backward(ctx, upstream, *args):
        nonlocal hits
        if (upstream is None or torch.is_grad_enabled() or len(ctx.saved_tensors) != 6
                or not _supported(ctx, upstream)):
            return original(ctx, upstream, *args)
        gradients = _backward(native_backward, ctx, upstream)
        hits += 1
        if hits == 1:
            print(f"QWEN_FLASH_DIRECT_BWD rank={rank} active", flush=True)
        return gradients

    backward._qwen_flash_direct_bwd = True
    FlashAttnFunc.backward = staticmethod(backward)
    atexit.register(lambda: print(f"QWEN_FLASH_DIRECT_BWD rank={rank} hits={hits}", flush=True))
