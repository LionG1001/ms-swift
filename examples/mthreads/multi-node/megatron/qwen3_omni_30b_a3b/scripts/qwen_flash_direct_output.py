"""Write the native FA2 result directly in the sequence-major projection layout."""

import atexit
import os
import torch
from functools import wraps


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
    atexit.register(lambda: print(f"QWEN_FLASH_DIRECT_OUTPUT rank={rank} hits={hits}", flush=True))
