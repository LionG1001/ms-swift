"""Checkpoint one chunk of the Omni audio convolution stem at a time."""

import ast
import atexit
import os
import torch
from functools import partial
from inspect import getsourcelines, unwrap
from qwen_runtime import VERIFY_WARMUP
from textwrap import dedent
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

_first_gelu = None
_recompute_layers = 3
_first_nhwc = False
_first_hits = 0


def _pack_middle_weights(encoder, features):
    if (not encoder.training or not torch.is_grad_enabled() or features.device.type != 'musa'
            or features.dtype != torch.bfloat16):
        return None
    return tuple(
        conv.weight.contiguous(memory_format=torch.channels_last) for conv in (encoder.conv2d2, encoder.conv2d3))


def _convolve(conv, chunk, packed_weight):
    if packed_weight is None:
        return F.gelu(conv(chunk))
    chunk = F.conv2d(chunk, packed_weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
    nhwc = chunk.permute(0, 2, 3, 1)
    if not nhwc.is_contiguous():
        raise RuntimeError('Expected the MUSA convolution output in channels-last storage')
    return F.gelu(nhwc).permute(0, 3, 1, 2)


def _enable_first_layout(conv):
    # Keep Module.__call__ intact, including hooks from the distributed wrapper.
    if getattr(conv, '_omni_channels_last', False):
        return
    if not isinstance(conv, torch.nn.Conv2d):
        raise TypeError(type(conv))
    native = conv._conv_forward
    checked = set()

    def forward(x, weight, bias):
        if (x.device.type != 'musa' or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
                or conv.padding_mode != 'zeros' or conv.groups != 1 or x.ndim != 4 or x.size(1) != 1):
            return native(x, weight, bias)
        # C=1 can satisfy both contiguity tests. Force the channel stride to one.
        if VERIFY_WARMUP and not checked:
            print(
                f"QWEN_CONV1_ENTER rank={os.environ['RANK']} shape={x.shape} stride={x.stride()} "
                f"weight={weight.shape} input_grad={x.requires_grad}",
                flush=True)
        if x.shape[2:] != (128, 100) or x.stride() != (12800, 128, 1, 128):
            return native(x, weight, bias)
        # The 4-D singleton-channel conversion does not preserve the transposed
        # input here. Pack the N,H,W planes and describe the singleton by stride.
        values = x[:, 0].contiguous().as_strided(x.shape, (12800, 1, 100, 1))
        if VERIFY_WARMUP and x.size(0) not in checked:
            if not torch.equal(x.cpu().contiguous().view(torch.int16), values.cpu().contiguous().view(torch.int16)):
                raise RuntimeError('Packed audio input differs from the transposed feature planes')
        y = native(values, weight.to(memory_format=torch.channels_last), bias)
        if VERIFY_WARMUP and x.size(0) not in checked:
            with torch.no_grad():
                # Limit temporary workspace in the first forward microbatch.
                ref = native(x, weight, bias)
                if any(not torch.equal(r.contiguous().view(torch.int16),
                                       t.contiguous().view(torch.int16)) for r, t in zip(ref.split(8), y.split(8))):
                    raise RuntimeError('NHWC conv1 output differs on real input')
                print(
                    f"QWEN_CONV1_CHECK rank={os.environ['RANK']} n={x.size(0)} grad={x.requires_grad} "
                    f"hooks={len(conv._forward_hooks), len(conv._forward_pre_hooks), len(conv._backward_hooks)} "
                    f"input={x.stride()} output={y.stride()}",
                    flush=True)
            checked.add(x.size(0))
        return y

    conv._conv_forward = forward
    conv._omni_channels_last = True


def _first_two(encoder, chunk, packed_weights):
    global _first_hits
    conv = encoder.conv2d1
    enabled = _first_nhwc and packed_weights is not None
    if enabled:
        _enable_first_layout(conv)
    chunk = conv(chunk)
    if enabled and chunk.stride(1) == 1 and chunk.is_contiguous(memory_format=torch.channels_last):
        chunk = F.gelu(chunk.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        _first_hits += 1
    else:
        first_activation = _first_gelu if packed_weights is not None and _first_gelu is not None else F.gelu
        chunk = first_activation(chunk)
    return _convolve(encoder.conv2d2, chunk, None if packed_weights is None else packed_weights[0])


def audio_stem(encoder, chunk, packed_weights=None):
    chunk = _first_two(encoder, chunk, packed_weights)
    return _convolve(encoder.conv2d3, chunk, None if packed_weights is None else packed_weights[1])


def checkpoint_audio_stem(encoder, chunk, packed_weights=None):
    if not encoder.training or not torch.is_grad_enabled():
        return audio_stem(encoder, chunk)
    if not getattr(encoder, '_qwen_reported_stem_checkpoint', False):
        print(
            f"QWEN_AUDIO_STEM_CHECKPOINT rank={os.environ.get('RANK', '?')} active layers={_recompute_layers}",
            flush=True)
        encoder._qwen_reported_stem_checkpoint = True
    if packed_weights is not None and not getattr(encoder, '_qwen_reported_stem_nhwc', False):
        print(f"QWEN_AUDIO_STEM_NHWC rank={os.environ.get('RANK', '?')} active", flush=True)
        encoder._qwen_reported_stem_nhwc = True
    if _recompute_layers == 2:
        chunk = checkpoint(_first_two, encoder, chunk, packed_weights, use_reentrant=False)
        return _convolve(encoder.conv2d3, chunk, None if packed_weights is None else packed_weights[1])
    return checkpoint(audio_stem, encoder, chunk, packed_weights, use_reentrant=False)


def install():
    global _first_gelu, _recompute_layers, _first_nhwc
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    original = unwrap(Qwen3OmniMoeAudioEncoder.forward)
    if getattr(original, '_qwen_stem_checkpoint', False):
        return
    _recompute_layers = int(os.environ.get('QWEN_AUDIO_STEM_RECOMPUTE_LAYERS', '3'))
    if _recompute_layers not in (2, 3):
        raise ValueError('Audio stem recomputation supports the first two or all three convolutions')
    lines, first_line = getsourcelines(original)
    source = dedent(''.join(lines))
    stem = ('        padded_embed = F.gelu(self.conv2d1(chunk))\n'
            '        padded_embed = F.gelu(self.conv2d2(padded_embed))\n'
            '        padded_embed = F.gelu(self.conv2d3(padded_embed))\n')
    if source.count(stem) != 1 or original.__code__.co_freevars:
        raise RuntimeError('The Omni audio convolution stem differs from the validated Transformers implementation')
    call = '        padded_embed = _qwen_checkpoint_audio_stem(self, chunk)\n'
    if os.environ.get('QWEN_AUDIO_STEM_NHWC') == '1':
        loop = '    for chunk in padded_feature.split(self.conv_chunksize, dim=0):\n'
        if source.count(loop) != 1:
            raise RuntimeError('The Omni audio convolution chunks differ from the validated implementation')
        source = source.replace(loop, '    _qwen_weights = _qwen_pack_middle_weights(self, padded_feature)\n' + loop)
        call = '        padded_embed = _qwen_checkpoint_audio_stem(self, chunk, _qwen_weights)\n'
        _first_nhwc = os.environ.get('QWEN_FIRST_CONV_NHWC') == '1'
        if _first_nhwc:
            rank = os.environ.get('RANK', '?')
            atexit.register(lambda: print(f'QWEN_FIRST_CONV_NHWC rank={rank} hits={_first_hits}', flush=True))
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
