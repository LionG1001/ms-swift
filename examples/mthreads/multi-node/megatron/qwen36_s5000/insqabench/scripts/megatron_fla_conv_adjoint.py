"""Reuse one FP32 SiLU adjoint in the packed Qwen GDN short-convolution backward."""

from collections import Counter
from functools import wraps

import torch
import triton
import triton.language as tl


@triton.jit
def _coordinates(offsets, chunks, BT: tl.constexpr, BD: tl.constexpr):
    chunk = tl.program_id(1)
    segment = tl.load(chunks + 2 * chunk)
    part = tl.load(chunks + 2 * chunk + 1)
    begin = tl.load(offsets + segment).to(tl.int32)
    end = tl.load(offsets + segment + 1).to(tl.int32)
    t = begin + part * BT + tl.arange(0, BT)
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    return chunk, begin, end, t, d


@triton.jit
def _adjoint(
    x, dy, weight, adj, offsets, chunks,
    XS1: tl.constexpr, XS2: tl.constexpr, YS1: tl.constexpr, YS2: tl.constexpr,
    D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
):
    _, begin, end, t, d = _coordinates(offsets, chunks, BT, BD)
    active = t < end
    z = tl.zeros((BT, BD), tl.float32)
    for tap in tl.static_range(4):
        s = t + tap - 3
        val = tl.load(x + s[:, None] * XS1 + d[None, :] * XS2,
                      (active & (s >= begin))[:, None], other=0).to(tl.float32)
        w = tl.load(weight + d * 4 + tap).to(tl.float32)
        z += val * w[None, :]
    # The native backward reads convolution preactivation rounded to BF16.
    z = tl.cast(z, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    dout = tl.load(dy + t[:, None] * YS1 + d[None, :] * YS2, active[:, None], other=0).to(tl.float32)
    sig = tl.sigmoid(z)
    value = dout * sig * (1 + z * (1 - sig))
    tl.store(adj + t[:, None] * D + d[None, :], value, active[:, None])


@triton.jit
def _input_and_weight_grad(
    x, adj, weight, dx, dw, offsets, chunks,
    XS1: tl.constexpr, XS2: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
):
    chunk, _, end, t, d = _coordinates(offsets, chunks, BT, BD)
    source = t[:, None] * XS1 + d[None, :] * XS2
    inp = tl.load(x + source, (t < end)[:, None], other=0).to(tl.float32)
    grad = tl.zeros((BT, BD), tl.float32)
    for shift in tl.static_range(4):
        s = t + shift
        a = tl.load(adj + s[:, None] * D + d[None, :], (s < end)[:, None], other=0)
        tap = 3 - shift
        w = tl.load(weight + d * 4 + tap).to(tl.float32)
        grad += a * w[None, :]
        dw_tile = tl.sum(a * inp, 0)
        tl.store(dw + chunk * D * 4 + d * 4 + tap, dw_tile)
    tl.store(dx + source, tl.cast(grad, tl.bfloat16, fp_downcast_rounding="rtne"), (t < end)[:, None])


def enable_packed_conv_adjoint():
    from fla.modules.conv.triton import ops
    from fla.ops.utils import prepare_chunk_indices

    original = ops.causal_conv1d_bwd
    counts = Counter()

    @wraps(original)
    def backward(
        x, dy, dht, weight=None, bias=None, residual=None, initial_state=None, activation=None,
        cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, BT=64, layout_fallback=False,
    ):
        if (
            x.device.type != "musa" or x.shape != (1, 16384, 8192) or x.dtype != torch.bfloat16
            or not x.is_contiguous() or dy.shape != x.shape or dy.dtype != x.dtype or dy.device != x.device
            or weight is None or weight.shape != (8192, 4) or weight.dtype != x.dtype
            or weight.device != x.device or not weight.is_contiguous()
            or cu_seqlens is None or cu_seqlens.ndim != 1 or not cu_seqlens.is_contiguous()
            or cu_seqlens.device != x.device or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or not all(v is None for v in (dht, bias, residual, initial_state))
            or activation not in ("silu", "swish") or BT != 64 or layout_fallback
            or (chunk_indices is not None and (
                chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2 or not chunk_indices.is_contiguous()
            ))
        ):
            counts["original"] += 1
            return original(x, dy, dht, weight, bias, residual, initial_state,
                            activation, cu_seqlens, cu_seqlens_cpu, chunk_indices, BT, layout_fallback)
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT, cu_seqlens_cpu=cu_seqlens_cpu)
        rows = chunk_indices.shape[0]
        width = x.shape[-1]
        grid = (width // 32, rows)
        adj = x.new_empty(x.shape, dtype=torch.float32)
        dx = torch.empty_like(x)
        partial_dw = weight.new_empty((rows, width, 4), dtype=torch.float32)
        _adjoint[grid](
            x, dy, weight, adj, cu_seqlens, chunk_indices, *x.stride()[1:], *dy.stride()[1:],
            D=width, BT=BT, BD=32, num_warps=4, num_stages=1,
        )
        _input_and_weight_grad[grid](
            x, adj, weight, dx, partial_dw, cu_seqlens, chunk_indices, *x.stride()[1:],
            D=width, BT=BT, BD=32, num_warps=4, num_stages=1,
        )
        dw = partial_dw.sum(0).to(weight)
        if not counts["fused"]:
            del adj, partial_dw
            ref_dx, ref_dw, _, _, _ = original(
                x, dy, dht, weight, bias, residual, initial_state, activation, cu_seqlens,
                cu_seqlens_cpu, chunk_indices, BT, layout_fallback,
            )
            end = int(cu_seqlens_cpu[-1] if cu_seqlens_cpu is not None else cu_seqlens[-1])
            if not torch.equal(ref_dx[:, :end], dx[:, :end]):
                raise RuntimeError("Packed convolution changed the first input gradient.")
            ref_dw = ref_dw.float()
            error = (dw.float() - ref_dw).norm() / ref_dw.norm().clamp_min(1e-12)
            if not 0 <= float(error) <= 5e-5:
                raise RuntimeError(f"Packed convolution changed the first weight gradient: {float(error):.3g}.")
            counts["verified"] += 1
        counts["fused"] += 1
        return dx, dw, None, None, None

    def restore():
        ops.causal_conv1d_bwd = original

    ops.causal_conv1d_bwd = backward
    return counts, restore
