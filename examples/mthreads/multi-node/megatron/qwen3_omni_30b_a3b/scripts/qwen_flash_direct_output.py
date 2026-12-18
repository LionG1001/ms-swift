"""Write the native FA2 result directly in the sequence-major projection layout."""

import atexit
import os
import torch
from functools import wraps
from qwen_runtime import VERIFY_WARMUP


def _supported(q, k, v, dropout_p, causal, window_size, softcap, alibi_slopes, return_softmax):
    return (q.device.type == 'musa' and q.shape == (2, 8192, 32, 128) and k.shape == v.shape == (2, 8192, 4, 128)
            and all(tensor.device == q.device and tensor.dtype == torch.bfloat16 and tensor.stride(-1) == 1
                    for tensor in (q, k, v)) and causal and dropout_p == 0 and window_size in ((-1, -1), (-1, 0))
            and softcap == 0 and alibi_slopes is None and not return_softmax)


def _forward(operation, q, k, v, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_softmax):
    batch, length, heads, width = q.shape
    target = q.new_empty((length, batch, heads, width)).permute(1, 2, 0, 3)
    output, lse, rng = operation(
        *(tensor.transpose(1, 2) for tensor in (q, k, v)),
        target,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        *window_size,
        softcap,
        return_softmax,
        None,
    )
    if output.data_ptr() != target.data_ptr() or output.stride() != target.stride():
        raise RuntimeError('muDNN dense attention did not honor the requested output layout')
    return output.transpose(1, 2), lse, None, rng


def install():
    rank = os.environ.get('RANK', '?')
    try:
        from flash_attn.backends import musa as backend

        native_forward = backend._resolve_extension_op('dense_fwd')
    except (ImportError, AttributeError, RuntimeError) as error:
        print(f"QWEN_FLASH_DIRECT_OUTPUT rank={rank} unavailable: {error}", flush=True)
        return

    original = backend.dense_fwd
    if getattr(original, '_qwen_flash_direct_output', False):
        return
    hits = 0

    @wraps(original)
    def forward(q, k, v, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_softmax):
        nonlocal hits
        options = (dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_softmax)
        if not _supported(q, k, v, dropout_p, causal, window_size, softcap, alibi_slopes, return_softmax):
            return original(q, k, v, *options)
        result = _forward(native_forward, q, k, v, *options)
        hits += 1
        if hits == 1:
            print(f"QWEN_FLASH_DIRECT_OUTPUT rank={rank} active", flush=True)
        return result

    forward._qwen_flash_direct_output = True
    backend.dense_fwd = forward
    if os.environ.get('QWEN_ATTENTION_BHSD') == '1':
        _install_head_view()
    atexit.register(lambda: print(f"QWEN_FLASH_DIRECT_OUTPUT rank={rank} hits={hits}", flush=True))


def _validate_layout(settings):
    required = {
        'QWEN_FLASH_DIRECT_BWD': '1',
        'QWEN_FLASH_DIRECT_OUTPUT': '1',
        'QWEN_MROPE': '1',
        'QWEN_MROPE_BATCH_FIRST': '1',
        'QWEN_MROPE_PAIRED': '1',
        'QWEN_MROPE_PAIRED_BLOCK': '2048',
    }
    if any(settings.get(k) != value for k, value in required.items()):
        raise ValueError('QWEN_ATTENTION_BHSD needs paired batch-first mRoPE at 2048 and both FA adapters')


def _install_head_view():
    """Restrict TE's transpose view to disjoint, already packed BF16 training heads."""
    import inspect
    import textwrap
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    original = backends.FlashAttention.forward
    if getattr(original, '_omni_head_view', False):
        return
    source = textwrap.dedent(inspect.getsource(original))
    old = 'x.transpose(0, 1).contiguous()'
    if source.count(old) != 2 or 'if all(not isinstance(x, Float8Tensor)' not in source:
        raise RuntimeError('Unexpected FlashAttention input conversion')
    # The first occurrence is TE's ordinary SBHD conversion. Preserve its
    # Float8 branch, attention selection, argument handling and output layout.
    code = source.replace(old, 'x.transpose(0, 1)', 1)
    namespace = {}
    exec('from __future__ import annotations\n' + code, original.__globals__, namespace)
    candidate = namespace['forward']
    hits = 0

    @wraps(original)
    def head_view(self, query_layer, key_layer, value_layer, *args, **kwargs):
        nonlocal hits
        tensors = (query_layer, key_layer, value_layer)
        if (os.environ.get('QWEN_ATTENTION_BHSD') != '1' or not self.training or self.attention_dropout != 0.0
                or query_layer.shape != (8192, 2, 32, 128) or key_layer.shape != (8192, 2, 4, 128)
                or value_layer.shape != key_layer.shape or
                not all(x.dtype == torch.bfloat16 and x.device.type == 'musa' and x.permute(1, 2, 0, 3).is_contiguous()
                        for x in tensors)):
            return original(self, *tensors, *args, **kwargs)
        result = candidate(self, *tensors, *args, **kwargs)
        if VERIFY_WARMUP and not hits:
            with torch.no_grad():
                ref = original(self, *tensors, *args, **kwargs)
                if not torch.equal(ref.contiguous().view(torch.int16), result.contiguous().view(torch.int16)):
                    raise RuntimeError('Unexpected FA forward difference')
                print(f"QWEN_HEAD_VIEW rank={os.environ['RANK']} checked=1", flush=True)
        hits += 1
        return result

    head_view._omni_head_view = True
    backends.FlashAttention.forward = head_view
    atexit.register(lambda: print(f"QWEN_HEAD_VIEW rank={os.environ['RANK']} hits={hits}", flush=True))
