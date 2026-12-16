"""Fuse first-convolution GELU with the NCHW-to-NHWC layout change."""

import os
import torch
import triton
import triton.language as tl
from functools import cache
from torch.nn import functional as F


@triton.jit
def _gelu_layout(x, upstream, table, output, channels: tl.constexpr, spatial: tl.constexpr, backward: tl.constexpr,
                 grad_nhwc: tl.constexpr, lookup: tl.constexpr):
    batch = tl.program_id(2)
    channel = tl.program_id(0) * 32 + tl.arange(0, 32)
    pixel = tl.program_id(1) * 64 + tl.arange(0, 64)
    mask = (channel[:, None] < channels) & (pixel[None, :] < spatial)
    nchw = (batch * channels + channel[:, None]) * spatial + pixel[None, :]
    nhwc = (batch * spatial + pixel[None, :]) * channels + channel[:, None]
    source = tl.load(x + nchw, mask, 0)
    if lookup:
        bits = source.to(tl.uint16, bitcast=True).to(tl.int32)
        value = tl.load(table + bits, mask, 0)
    else:
        x_fp32 = source.to(tl.float32)
        cdf = 0.5 * (1 + tl.erf(x_fp32 * 0.7071067811865476))
        if backward:
            pdf = 0.3989422804014327 * tl.exp(-0.5 * x_fp32 * x_fp32)
            value = cdf + x_fp32 * pdf
        else:
            value = x_fp32 * cdf
    if backward:
        grad = tl.load(upstream + (nhwc if grad_nhwc else nchw), mask, 0).to(tl.float32)
        tl.store(output + nchw, grad * value, mask)
    else:
        tl.store(output + nhwc, value, mask)


@cache
def _lookup_tables(device):
    # Enumerate every BF16 bit pattern before evaluating the native GELU.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(device)
    fp32 = values.float()
    derivative = torch.ops.aten.gelu_backward(torch.ones_like(fp32), fp32)
    return F.gelu(values), derivative


class GeluToNhwc(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, lookup):
        table, derivative = _lookup_tables(x.device) if lookup else (x, x)
        ctx.save_for_backward(x, derivative)
        ctx.lookup = lookup
        output = torch.empty_like(x, memory_format=torch.channels_last)
        n, c, h, w = x.shape
        _gelu_layout[(triton.cdiv(c, 32), triton.cdiv(h * w, 64), n)](x, x, table, output, c, h * w, False, False,
                                                                      lookup)
        return output

    @staticmethod
    def backward(ctx, upstream):
        x, derivative = ctx.saved_tensors
        channels_last = upstream.is_contiguous(memory_format=torch.channels_last)
        if not channels_last and not upstream.is_contiguous():
            upstream = upstream.contiguous()
        output = torch.empty_like(x)
        n, c, h, w = x.shape
        _gelu_layout[(triton.cdiv(c, 32), triton.cdiv(h * w, 64), n)](x, upstream, derivative, output, c, h * w, True,
                                                                      channels_last, ctx.lookup)
        return output, None


_reported = False


def gelu_to_nhwc(x, *, lookup=False):
    global _reported
    if x.device.type != 'musa' or x.dtype != torch.bfloat16 or x.ndim != 4 or not x.is_contiguous():
        return F.gelu(x)
    if not _reported:
        print(f"QWEN_AUDIO_FIRST_GELU_NHWC rank={os.environ.get('RANK', '?')} active", flush=True)
        _reported = True
    return GeluToNhwc.apply(x, lookup)
