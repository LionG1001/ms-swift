"""Fuse the exact BF16 eager mRoPE arithmetic for Omni Q/K tensors."""

import atexit
import os
import torch
import triton
import triton.language as tl
from collections import Counter
from contextlib import contextmanager
from functools import wraps


@triton.jit
def _bf16(value, interpreter: tl.constexpr):
    if interpreter:
        # The CPU interpreter's BF16 RTNE implementation does not handle ties.
        bits = value.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        value = rounded.to(tl.float32, bitcast=True)
    return value.to(tl.bfloat16, fp_downcast_rounding='rtne')


@triton.jit
def _rotate(source, cos, sin, output, size, batch: tl.constexpr, heads: tl.constexpr, width: tl.constexpr,
            ss: tl.constexpr, sb: tl.constexpr, sh: tl.constexpr, sd: tl.constexpr, backward: tl.constexpr,
            interpreter: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    dim = idx % width
    head = (idx // width) % heads
    token = idx // (heads * width)
    base = (token // batch) * ss + (token % batch) * sb + head * sh
    other = (dim + width // 2) % width
    active = idx < size
    x = tl.load(source + base + dim * sd, active, 0).to(tl.float32)
    pair = tl.load(source + base + other * sd, active, 0).to(tl.float32)
    c = tl.load(cos + token * width + dim, active, 0).to(tl.float32)
    if backward:
        s = tl.load(sin + token * width + other, active, 0).to(tl.float32)
        pair = tl.where(dim < width // 2, pair, -pair)
    else:
        s = tl.load(sin + token * width + dim, active, 0).to(tl.float32)
        pair = tl.where(dim < width // 2, -pair, pair)
    # Megatron rounds both products to BF16 before summing them.
    direct = _bf16(x * c, interpreter).to(tl.float32)
    rotated = _bf16(pair * s, interpreter).to(tl.float32)
    tl.store(output + idx, _bf16(direct + rotated, interpreter), active)


def rotate(source, cos, sin, *, backward=False):
    _, batch, heads, width = source.shape
    output = source.new_empty(source.shape)
    block = 1024
    _rotate[(triton.cdiv(source.numel(), block), )](
        source,
        cos,
        sin,
        output,
        source.numel(),
        batch,
        heads,
        width,
        *source.stride(),
        backward,
        source.device.type == 'cpu',
        block,
        enable_fp_fusion=False,
    )
    return output


class MRoPE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, source, cos, sin):
        ctx.save_for_backward(cos, sin)
        return rotate(source, cos, sin)

    @staticmethod
    def backward(ctx, upstream):
        cos, sin = ctx.saved_tensors
        return rotate(upstream, cos, sin, backward=True), None, None


@triton.jit
def _paired_results(left, right, cos_left, cos_right, sin_left, sin_right, backward: tl.constexpr,
                    interpreter: tl.constexpr):
    direct_left = _bf16(left * cos_left, interpreter).to(tl.float32)
    direct_right = _bf16(right * cos_right, interpreter).to(tl.float32)
    if backward:
        rotated_left = _bf16(right * sin_right, interpreter).to(tl.float32)
        rotated_right = _bf16(-left * sin_left, interpreter).to(tl.float32)
    else:
        rotated_left = _bf16(-right * sin_left, interpreter).to(tl.float32)
        rotated_right = _bf16(left * sin_right, interpreter).to(tl.float32)
    return _bf16(direct_left + rotated_left, interpreter), _bf16(direct_right + rotated_right, interpreter)


@triton.jit
def _rotate_pairs(source, cos, sin, output, size, batch: tl.constexpr, heads: tl.constexpr, half: tl.constexpr,
                  ss: tl.constexpr, sb: tl.constexpr, sh: tl.constexpr, sd: tl.constexpr, backward: tl.constexpr,
                  interpreter: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    dim = idx % half
    head = (idx // half) % heads
    token = idx // (heads * half)
    base = (token // batch) * ss + (token % batch) * sb + head * sh
    active = idx < size
    left = tl.load(source + base + dim * sd, active, 0).to(tl.float32)
    right = tl.load(source + base + (dim + half) * sd, active, 0).to(tl.float32)
    table = token * (2 * half) + dim
    cos_left = tl.load(cos + table, active, 0).to(tl.float32)
    cos_right = tl.load(cos + table + half, active, 0).to(tl.float32)
    sin_left = tl.load(sin + table, active, 0).to(tl.float32)
    sin_right = tl.load(sin + table + half, active, 0).to(tl.float32)
    result_left, result_right = _paired_results(
        left,
        right,
        cos_left,
        cos_right,
        sin_left,
        sin_right,
        backward,
        interpreter,
    )
    target = (idx // half) * (2 * half) + dim
    tl.store(output + target, result_left, active)
    tl.store(output + target + half, result_right, active)


@triton.jit
def _rotate_grouped_heads(
    source,
    cos,
    sin,
    output,
    tokens,
    batch: tl.constexpr,
    heads: tl.constexpr,
    half: tl.constexpr,
    ss: tl.constexpr,
    sb: tl.constexpr,
    sh: tl.constexpr,
    sd: tl.constexpr,
    token_tile: tl.constexpr,
    head_tile: tl.constexpr,
    backward: tl.constexpr,
    interpreter: tl.constexpr,
    batch_first: tl.constexpr,
    bhsd: tl.constexpr,
):
    token = tl.program_id(0) * token_tile + tl.arange(0, token_tile)
    head = tl.program_id(1) * head_tile + tl.arange(0, head_tile)
    dim = tl.arange(0, half)
    token_mask = token < tokens
    mask = token_mask[:, None, None] & (head[None, :, None] < heads)
    source_token = (token // batch) * ss + (token % batch) * sb
    source_row = source_token[:, None, None] + (head * sh)[None, :, None]
    left = tl.load(source + source_row + (dim * sd)[None, None, :], mask, 0).to(tl.float32)
    right = tl.load(source + source_row + ((dim + half) * sd)[None, None, :], mask, 0).to(tl.float32)

    table = token[:, None] * (2 * half) + dim[None, :]
    cos_left = tl.load(cos + table, token_mask[:, None], 0).to(tl.float32)
    cos_right = tl.load(cos + table + half, token_mask[:, None], 0).to(tl.float32)
    sin_left = tl.load(sin + table, token_mask[:, None], 0).to(tl.float32)
    sin_right = tl.load(sin + table + half, token_mask[:, None], 0).to(tl.float32)

    result_left, result_right = _paired_results(
        left,
        right,
        cos_left[:, None, :],
        cos_right[:, None, :],
        sin_left[:, None, :],
        sin_right[:, None, :],
        backward,
        interpreter,
    )
    if batch_first:
        token = (token % batch) * (tokens // batch) + token // batch
    if bhsd:
        length = tokens // batch
        target = (((token // length * heads)[:, None, None] + head[None, :, None]) * length +
                  (token % length)[:, None, None]) * (2 * half) + dim[None, None, :]
    else:
        target = (token[:, None, None] * heads + head[None, :, None]) * (2 * half) + dim[None, None, :]
    tl.store(output + target, result_left, mask)
    tl.store(output + target + half, result_right, mask)


def rotate_pairs(source, cos, sin, block, *, backward=False):
    _, batch, heads, width = source.shape
    if block == 2048 and width == 128 and heads in (4, 32) and source.device.type == 'musa':
        batch_first = not backward and os.environ.get('QWEN_MROPE_BATCH_FIRST') == '1'
        bhsd = batch_first and os.environ.get('QWEN_ATTENTION_BHSD') == '1'
        if bhsd:
            output = source.new_empty((batch, heads, source.shape[0], width)).permute(2, 0, 1, 3)
        elif batch_first:
            output = source.new_empty((batch, source.shape[0], heads, width)).transpose(0, 1)
        else:
            output = source.new_empty(source.shape)
        tokens = source.shape[0] * batch
        token_tile, head_tile = (4, 8) if heads == 32 else (8, 4)
        _rotate_grouped_heads[(triton.cdiv(tokens, token_tile), triton.cdiv(heads, head_tile))](
            source,
            cos,
            sin,
            output,
            tokens,
            batch,
            heads,
            width // 2,
            *source.stride(),
            token_tile,
            head_tile,
            backward,
            False,
            batch_first,
            bhsd,
            num_warps=8,
            enable_fp_fusion=False,
        )
        return output
    output = source.new_empty(source.shape)
    size = source.numel() // 2
    _rotate_pairs[(triton.cdiv(size, block), )](
        source,
        cos,
        sin,
        output,
        size,
        batch,
        heads,
        width // 2,
        *source.stride(),
        backward,
        source.device.type == 'cpu',
        block,
        enable_fp_fusion=False,
    )
    return output


class PairedMRoPE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, source, cos, sin, block):
        ctx.save_for_backward(cos, sin)
        ctx.block = block
        return rotate_pairs(source, cos, sin, block)

    @staticmethod
    def backward(ctx, upstream):
        cos, sin = ctx.saved_tensors
        return rotate_pairs(upstream, cos, sin, ctx.block, backward=True), None, None, None


def coefficients(freqs):
    return tuple(op(freqs).to(torch.bfloat16).contiguous() for op in (torch.cos, torch.sin))


def install():
    from mcore_bridge.model.modules.transformer_layer import TransformerLayer
    from megatron.core.models.common.embeddings import rope_utils

    original_context = TransformerLayer._patch_apply_rotary_pos_emb
    if getattr(original_context, '_qwen_mrope', False):
        return
    counts = Counter()
    paired = os.environ.get('QWEN_MROPE_PAIRED', '0') == '1'
    paired_block = int(os.environ.get('QWEN_MROPE_PAIRED_BLOCK', '1024'))
    batch_first = os.environ.get('QWEN_MROPE_BATCH_FIRST') == '1'
    if batch_first and (not paired or paired_block != 2048):
        raise ValueError('Batch-first storage requires paired RoPE with block 2048 and flat Q/K backward')
    if paired and paired_block not in (1024, 2048):
        raise ValueError('Paired mRoPE supports tile sizes 1024 and 2048')
    if paired:
        counts['paired_block'] = paired_block
    rank = os.environ.get('RANK', '?')

    @wraps(original_context)
    @contextmanager
    def patch(layer):
        with original_context(layer):
            if (layer.config.apply_rope_fusion or layer.config.multi_latent_attention
                    or layer.config.attention_scaling != 1.0):
                yield
                return
            original = rope_utils._apply_rotary_pos_emb_bshd

            @wraps(original)
            def apply(t,
                      freqs,
                      rotary_interleaved=False,
                      mla_rotary_interleaved=None,
                      multi_latent_attention=None,
                      mscale=1.0,
                      inverse=False,
                      mla_output_remove_interleaving=False,
                      **kwargs):
                if (t.device.type != 'musa' or t.dtype != torch.bfloat16 or t.ndim != 4 or not t.numel()
                        or t.shape[-1] != 128 or freqs.shape != (*t.shape[:2], 1, t.shape[-1])
                        or freqs.device != t.device or freqs.requires_grad or rotary_interleaved
                        or mla_rotary_interleaved or multi_latent_attention or inverse or mla_output_remove_interleaving
                        or kwargs):
                    counts['fallback'] += 1
                    if counts['fallback'] == 1:
                        print(
                            f"QWEN_MROPE fallback rank={rank} input={tuple(t.shape)} "
                            f"freqs={tuple(freqs.shape)} dtype={t.dtype}",
                            flush=True)
                    return original(t, freqs, rotary_interleaved, mla_rotary_interleaved, multi_latent_attention,
                                    mscale, inverse, mla_output_remove_interleaving, **kwargs)
                version = None if freqs.is_inference() else freqs._version
                saved = getattr(freqs, '_qwen_mrope_tables', None)
                if saved is None or saved[0] != version or version is None:
                    tables = coefficients(freqs)
                    if version is not None:
                        freqs._qwen_mrope_tables = (version, tables)
                    counts['table_builds'] += 1
                else:
                    tables = saved[1]
                counts['fused'] += 1
                if counts['fused'] == 1:
                    print(f"QWEN_MROPE active rank={rank} shape={tuple(t.shape)}", flush=True)
                if paired:
                    counts['paired'] += 1
                    if paired_block == 2048 and t.shape[2] in (4, 32):
                        counts['grouped_heads'] += 1
                        if batch_first:
                            counts['batch_first'] += 1
                    return PairedMRoPE.apply(t, *tables, paired_block)
                return MRoPE.apply(t, *tables)

            rope_utils._apply_rotary_pos_emb_bshd = apply
            try:
                yield
            finally:
                rope_utils._apply_rotary_pos_emb_bshd = original

    patch._qwen_mrope = True
    TransformerLayer._patch_apply_rotary_pos_emb = patch
    atexit.register(lambda: print(f"QWEN_MROPE rank={rank} counts={dict(counts)}", flush=True))
