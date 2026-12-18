"""Use one program per expert row and the native fused FP32 SwiGLU arithmetic."""

import atexit
import os
import torch
import triton
import triton.language as tl
from functools import wraps


@triton.jit
def _forward(source, weights, output, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, block)
    active = column < width
    offset = row * (2 * width) + column
    gate = tl.load(source + offset, active, 0).to(tl.float32)
    up = tl.load(source + offset + width, active, 0).to(tl.float32)
    weight = tl.load(weights + row).to(tl.float32)
    silu = gate * tl.sigmoid(gate)
    tl.store(output + row * width + column, (silu * up) * weight, active)


@triton.jit
def _backward(source, weights, upstream, dx, dw, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, block)
    active = column < width
    offset = row * (2 * width) + column
    gate = tl.load(source + offset, active, 0).to(tl.float32)
    up = tl.load(source + offset + width, active, 0).to(tl.float32)
    grad = tl.load(upstream + row * width + column, active, 0).to(tl.float32)
    weight = tl.load(weights + row).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    weighted_grad = grad * weight
    dgate = ((weighted_grad * sigmoid) * (1 + gate * (1 - sigmoid))) * up
    tl.store(dx + offset, dgate, active)
    tl.store(dx + offset + width, weighted_grad * silu, active)
    tl.store(dw + row, tl.sum((silu * up) * grad, axis=0))


class FusedWeightedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, weights):
        rows, _ = source.shape
        output = source.new_empty((rows, 768))
        _forward[(rows,)](source, weights, output, 768, 1024, num_warps=4)
        ctx.save_for_backward(source, weights)
        return output

    @staticmethod
    def backward(ctx, upstream):
        source, weights = ctx.saved_tensors
        dx = torch.empty_like(source)
        dw = torch.empty_like(weights)
        _backward[(source.shape[0],)](source, weights, upstream.contiguous(), dx, dw, 768, 1024, num_warps=4)
        return dx, dw


def _supported(source, bias, weights, fp8_input_store):
    return (
        bias is None
        and not fp8_input_store
        and weights is not None
        and source.device.type == 'musa'
        and source.dtype == torch.bfloat16
        and source.ndim == 2
        and source.shape[1] == 1536
        and source.shape[0] > 0
        and weights.device == source.device
        and weights.dtype == source.dtype
        and weights.shape == (source.shape[0], 1)
        and source.is_contiguous()
        and weights.is_contiguous()
    )


def install():
    from megatron.core.transformer.moe import experts

    rank = os.environ.get('RANK', '?')
    original = experts.weighted_bias_swiglu_impl
    if getattr(original, '_qwen_weighted_swiglu', False):
        return
    hits = 0

    @wraps(original)
    def fused(source, bias, weights, fp8_input_store=False):
        nonlocal hits
        if not _supported(source, bias, weights, fp8_input_store):
            return original(source, bias, weights, fp8_input_store)
        result = FusedWeightedSwiGLU.apply(source, weights)
        hits += 1
        if hits == 1:
            print(f'QWEN_WEIGHTED_SWIGLU rank={rank} active rows={source.shape[0]}', flush=True)
        return result

    fused._qwen_weighted_swiglu = True
    experts.weighted_bias_swiglu_impl = fused
    atexit.register(lambda: print(f'QWEN_WEIGHTED_SWIGLU rank={rank} hits={hits}', flush=True))
