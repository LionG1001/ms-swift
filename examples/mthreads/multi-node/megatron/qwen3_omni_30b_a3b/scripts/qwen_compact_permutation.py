"""Compact the local 32-expert TE row map while preserving expert-column order."""
import os
import torch
import transformer_engine_torch as tex
import triton
import triton.language as tl
from transformer_engine.pytorch.constants import TE_DType


@triton.jit
def _block_counts(mask, counts, tokens, blocks, TILE: tl.constexpr, REVERSE: tl.constexpr):
    block = tl.program_id(0)
    rows = block * TILE + tl.arange(0, TILE)
    expert = tl.program_id(1)
    selected = tl.load(mask + rows * 32 + expert, rows < tokens, 0)
    if REVERSE:
        expert = 31 - expert
    tl.store(counts + expert * blocks + block, tl.sum(selected.to(tl.int32), 0))


@triton.jit
def _compact(mask, probabilities, offsets, mapping, packed_probs, tokens, blocks, inverse, TILE: tl.constexpr,
             REVERSE: tl.constexpr):
    block = tl.program_id(0)
    rows = block * TILE + tl.arange(0, TILE)
    experts = tl.arange(0, 32)
    pos = rows[:, None] * 32 + experts[None, :]
    selected = tl.load(mask + pos, rows[:, None] < tokens, 0)
    flags = selected.to(tl.int32)
    physical = 31 - experts if REVERSE else experts
    if inverse is not None:
        physical = tl.load(inverse + physical).to(tl.int32)
    prior = physical * blocks + block - 1
    first = tl.load(offsets + prior, prior >= 0, 0)
    destination = first[None, :] + tl.cumsum(flags, 0) - 1
    slot = tl.cumsum(flags, 1) - 1
    target = rows[:, None] * 8 + slot
    tl.store(mapping + target, destination.to(tl.int64), selected)
    p = tl.load(probabilities + pos, selected, 0)
    tl.store(packed_probs + target, p, selected)


@triton.jit
def _unpack_grad(mask, compact, dense, tokens, TILE: tl.constexpr):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    experts = tl.arange(0, 32)
    pos = rows[:, None] * 32 + experts[None, :]
    valid = rows[:, None] < tokens
    selected = tl.load(mask + pos, valid, 0)
    slot = tl.cumsum(selected.to(tl.int32), 1) - 1
    values = tl.load(compact + rows[:, None] * 8 + slot, selected, 0)
    tl.store(dense + pos, values, valid)


@triton.jit
def _tile_counts(mask, totals, tokens, blocks, size: tl.constexpr, reverse: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * size + tl.arange(0, size)
    col = tl.arange(0, 32)
    value = tl.load(mask + row[:, None] * 32 + col[None, :], row[:, None] < tokens, 0)
    dest = 31 - col if reverse else col
    tl.store(totals + dest * blocks + tile, tl.sum(value.to(tl.float32), 0).to(tl.int32))


def block_counts(mask, reverse=False):
    tokens = mask.shape[0]
    blocks = triton.cdiv(tokens, 64)
    counts = torch.empty((32, blocks), device=mask.device, dtype=torch.int32)
    if os.environ.get('QWEN_COUNTS_FIRST') == '1':
        _tile_counts[(blocks, )](mask, counts, tokens, blocks, 64, reverse)
    else:
        _block_counts[(blocks, 32)](mask, counts, tokens, blocks, 64, reverse)
    return counts


def build_mapping(mask, probs, reverse=False, *, counts=None, slots=None):
    tokens = mask.shape[0]
    tile = 64
    blocks = triton.cdiv(tokens, tile)
    if counts is None:
        counts = block_counts(mask, reverse)
    prefix = torch.cumsum(counts.flatten(), dim=0, dtype=torch.int32)
    mapping = torch.full((tokens, 8), -1, device=mask.device, dtype=torch.int64)
    packed_probs = torch.empty((tokens, 8), device=mask.device, dtype=probs.dtype)
    _compact[(blocks, )](mask, probs, prefix, mapping, packed_probs, tokens, blocks,
                         None if slots is None else slots.inverse, tile, reverse)
    return mapping, packed_probs


def unpack_gradients(mapping, mask, dy, dp):
    tokens, _ = mask.shape
    empty = torch.empty(0)
    dx, compact = tex.moe_unpermute_mask(TE_DType[dy.dtype], dy.contiguous(), mapping, empty, dp.contiguous(), tokens,
                                         8, dy.size(1), empty)
    dense = torch.empty(mask.shape, device=dp.device, dtype=dp.dtype)
    _unpack_grad[(triton.cdiv(tokens, 64), )](mask, compact, dense, tokens, 64)
    return dx, dense


class CompactDispatch(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, mask, probs, routed_rows):
        tokens, width = x.shape
        mapping, packed_probs = build_mapping(mask, probs)
        y, p = tex.moe_permute_mask(TE_DType[x.dtype], x, mapping, packed_probs, tokens, 8, routed_rows, width)
        transpose = mapping.T.contiguous()
        ctx.mark_non_differentiable(transpose)
        ctx.save_for_backward(transpose, mask)
        return y, transpose, p

    @staticmethod
    def backward(ctx, dy, _index_grad, dp):
        mapping, mask = ctx.saved_tensors
        dx, dense = unpack_gradients(mapping, mask, dy, dp)
        return dx, None, dense, None
