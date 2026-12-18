"""Checkpoint one chunk of the Omni audio convolution stem at a time."""

import ast
import os
import torch
from functools import partial
from inspect import getsourcelines, unwrap
from textwrap import dedent
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

_first_gelu = None
_recompute_layers = 3


def _pack_middle_weights(encoder, features):
    if (
        not encoder.training
        or not torch.is_grad_enabled()
        or features.device.type != 'musa'
        or features.dtype != torch.bfloat16
    ):
        return None
    return tuple(
        conv.weight.contiguous(memory_format=torch.channels_last) for conv in (encoder.conv2d2, encoder.conv2d3)
    )


def _convolve(conv, chunk, packed_weight):
    if packed_weight is None:
        return F.gelu(conv(chunk))
    chunk = F.conv2d(chunk, packed_weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
    nhwc = chunk.permute(0, 2, 3, 1)
    if not nhwc.is_contiguous():
        raise RuntimeError('Expected the MUSA convolution output in channels-last storage')
    return F.gelu(nhwc).permute(0, 3, 1, 2)


def _first_two(encoder, chunk, packed_weights):
    first_activation = _first_gelu if packed_weights is not None and _first_gelu is not None else F.gelu
    conv = encoder.conv2d1
    if (
        packed_weights is not None
        and chunk.shape[1:] == (1, 128, 100)
        and not chunk.requires_grad
        and conv.weight.shape == (480, 1, 3, 3)
        and conv.stride == (2, 2)
        and conv.padding == (1, 1)
        and conv.dilation == (1, 1)
    ):
        _counts36[0] += 1
        if _counts36[0] == 1:
            with torch.no_grad():
                from qwen_audio_gelu import gelu_to_nhwc

                sub = chunk[:8].contiguous()
                native = conv(sub)
                ref = gelu_to_nhwc(native, lookup=True).permute(0, 2, 3, 1).contiguous().view(-1, 480)
                m = sub.shape[0] * 3200
                patch = sub.new_empty(m, 9)
                _patch36[(triton.cdiv(m, 128),)](sub, patch, m, 16)
                assert torch.equal(
                    patch, F.unfold(sub.float(), 3, padding=1, stride=2).transpose(1, 2).reshape(m, 9).bfloat16()
                )
                w = conv.weight.flatten(1)
                b = conv.bias
                for label, val in [
                    ('current', F.linear(patch, w, b)),
                    ('separate', F.linear(patch, w) + b),
                    ('fp32', F.linear(patch.float(), w.float(), b.float()).bfloat16()),
                    ('biasfirst', F.linear(F.pad(patch, (1, 0), value=1.0), torch.cat([b[:, None], w], 1))),
                    ('biaslast', F.linear(F.pad(patch, (0, 1), value=1.0), torch.cat([w, b[:, None]], 1))),
                ]:
                    val = F.gelu(val)
                    diff = val.float() - ref.float()
                    print(
                        f'STEMCHECK36 rank={os.environ["RANK"]} mode={label} n={diff.numel()} neq={diff.count_nonzero().item()} max={diff.abs().max().item()} rel={(diff.norm() / ref.float().norm()).item()}',
                        flush=True,
                    )
        chunk = alt(chunk.contiguous(), conv.weight, conv.bias)
    else:
        if not _counts36[1]:
            print(
                f'PATCHFALL36 shape={chunk.shape} grad={chunk.requires_grad} packed={packed_weights is not None}',
                flush=True,
            )
        _counts36[1] += 1
        chunk = first_activation(encoder.conv2d1(chunk))
    return _convolve(encoder.conv2d2, chunk, None if packed_weights is None else packed_weights[0])


def audio_stem(encoder, chunk, packed_weights=None):
    chunk = _first_two(encoder, chunk, packed_weights)
    return _convolve(encoder.conv2d3, chunk, None if packed_weights is None else packed_weights[1])


def checkpoint_audio_stem(encoder, chunk, packed_weights=None):
    if not encoder.training or not torch.is_grad_enabled():
        return audio_stem(encoder, chunk)
    if not getattr(encoder, '_qwen_reported_stem_checkpoint', False):
        print(
            f'QWEN_AUDIO_STEM_CHECKPOINT rank={os.environ.get("RANK", "?")} active layers={_recompute_layers}',
            flush=True,
        )
        encoder._qwen_reported_stem_checkpoint = True
    if packed_weights is not None and not getattr(encoder, '_qwen_reported_stem_nhwc', False):
        print(f'QWEN_AUDIO_STEM_NHWC rank={os.environ.get("RANK", "?")} active', flush=True)
        encoder._qwen_reported_stem_nhwc = True
    if _recompute_layers == 2:
        chunk = checkpoint(_first_two, encoder, chunk, packed_weights, use_reentrant=False)
        return _convolve(encoder.conv2d3, chunk, None if packed_weights is None else packed_weights[1])
    return checkpoint(audio_stem, encoder, chunk, packed_weights, use_reentrant=False)


def install():
    global _first_gelu, _recompute_layers
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    original = unwrap(Qwen3OmniMoeAudioEncoder.forward)
    if getattr(original, '_qwen_stem_checkpoint', False):
        return
    _recompute_layers = int(os.environ.get('QWEN_AUDIO_STEM_RECOMPUTE_LAYERS', '3'))
    if _recompute_layers not in (2, 3):
        raise ValueError('Audio stem recomputation supports the first two or all three convolutions')
    lines, first_line = getsourcelines(original)
    source = dedent(''.join(lines))
    stem = (
        '        padded_embed = F.gelu(self.conv2d1(chunk))\n'
        '        padded_embed = F.gelu(self.conv2d2(padded_embed))\n'
        '        padded_embed = F.gelu(self.conv2d3(padded_embed))\n'
    )
    if source.count(stem) != 1 or original.__code__.co_freevars:
        raise RuntimeError('The Omni audio convolution stem differs from the validated Transformers implementation')
    call = '        padded_embed = _qwen_checkpoint_audio_stem(self, chunk)\n'
    if os.environ.get('QWEN_AUDIO_STEM_NHWC') == '1':
        loop = '    for chunk in padded_feature.split(self.conv_chunksize, dim=0):\n'
        if source.count(loop) != 1:
            raise RuntimeError('The Omni audio convolution chunks differ from the validated implementation')
        source = source.replace(loop, '    _qwen_weights = _qwen_pack_middle_weights(self, padded_feature)\n' + loop)
        call = '        padded_embed = _qwen_checkpoint_audio_stem(self, chunk, _qwen_weights)\n'
        first_gelu_mode = os.environ.get('QWEN_AUDIO_FIRST_GELU_NHWC')
        if first_gelu_mode in ('1', 'lookup'):
            from qwen_audio_gelu import gelu_to_nhwc

            _first_gelu = partial(gelu_to_nhwc, lookup=first_gelu_mode == 'lookup')
    updated = source.replace(stem, call)
    parsed = ast.parse(updated)
    parsed.body[0].decorator_list = []
    ast.increment_lineno(parsed, first_line - 1)
    namespace = {}
    exec(compile(parsed, original.__code__.co_filename, 'exec'), original.__globals__, namespace)
    # The existing Transformers wrappers retain the original function object.
    original.__globals__['_qwen_checkpoint_audio_stem'] = checkpoint_audio_stem
    original.__globals__['_qwen_pack_middle_weights'] = _pack_middle_weights
    original.__code__ = namespace['forward'].__code__
    original._qwen_stem_checkpoint = True
    prev = original.__globals__['chunk_and_pad_features']

    def vector_pad(input_features, feature_lens, n_window, kwargs=None):
        if (
            n_window != 50
            or input_features.ndim != 2
            or input_features.shape[0] != 128
            or (kwargs and any(k in kwargs for k in ('padded_feature', 'chunk_lengths')))
            or input_features.requires_grad
        ):
            pad_hits[1] += 1
            return prev(input_features, feature_lens, n_window, kwargs=kwargs)
        lengths = feature_lens.tolist()
        if not lengths or min(lengths) <= 0 or max(lengths) < 100 or sum(lengths) != input_features.shape[1]:
            pad_hits[1] += 1
            return prev(input_features, feature_lens, n_window, kwargs=kwargs)
        chunks = []
        for length in lengths:
            chunks.extend([100] * (length // 100))
            if length % 100:
                chunks.append(length % 100)
        lens = torch.tensor(chunks, device=input_features.device, dtype=torch.long)
        j = torch.arange(100, device=input_features.device)
        offsets = (lens.cumsum(0) - lens)[:, None] + j
        mask = j[None, :] >= lens[:, None]
        idx = offsets.masked_fill(mask, 0).flatten()
        out = input_features.T.index_select(0, idx).view(len(chunks), 100, 128)
        out.masked_fill_(mask[:, :, None], 0)
        result = out.transpose(1, 2)
        if pad_hits[0] == 0:
            ref, l = prev(input_features, feature_lens, n_window, kwargs=kwargs)
            assert torch.equal(result, ref) and torch.equal(lens, l) and result.stride() == ref.stride()
            print(
                f'PADEQ36 rank={os.environ["RANK"]} lengths={lengths} chunks={len(chunks)} tail={chunks[-1]}',
                flush=True,
            )
        pad_hits[0] += 1
        return result, lens

    original.__globals__['chunk_and_pad_features'] = vector_pad


import triton, triton.language as tl, atexit

_counts36 = [0, 0]
atexit.register(lambda: print(f'PATCH36 rank={os.environ.get("RANK")} counts={_counts36}', flush=True))


@triton.jit
def _patch36(x, y, N: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0) * 128 + tl.arange(0, 128)[:, None]
    k = tl.arange(0, K)[None, :]
    f = (r // 50 % 64) * 2 + k // 3 - 1
    t = (r % 50) * 2 + k % 3 - 1
    v = tl.load(x + (r // 3200) * 12800 + f * 100 + t, (r < N) & (f >= 0) & (t >= 0) & (k < 9), 0.0)
    tl.store(y + r * 9 + k, v, (r < N) & (k < 9))


def alt(x, w, b):
    m = x.shape[0] * 3200
    patch = x.new_empty(m, 9)
    _patch36[(triton.cdiv(m, 128),)](x, patch, m, 16)
    return F.gelu(F.linear(patch, w.flatten(1), b)).view(-1, 64, 50, 480).permute(0, 3, 1, 2)


pad_hits = [0, 0]
atexit.register(lambda: print(f'PAD36 rank={os.environ["RANK"]} hits={pad_hits}', flush=True))
