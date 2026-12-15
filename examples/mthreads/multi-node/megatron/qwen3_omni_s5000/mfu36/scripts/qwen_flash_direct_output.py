"""Write the native FA2 result directly in the sequence-major projection layout."""

import atexit
import os
import torch
from functools import wraps


def _supported(q, k, v, dropout_p, causal, window_size, softcap, alibi_slopes, return_softmax):
    return (
        q.device.type == 'musa'
        and q.shape == (2, 8192, 32, 128)
        and k.shape == v.shape == (2, 8192, 4, 128)
        and all(
            tensor.device == q.device and tensor.dtype == torch.bfloat16 and tensor.stride(-1) == 1
            for tensor in (q, k, v)
        )
        and causal
        and dropout_p == 0
        and window_size in ((-1, -1), (-1, 0))
        and softcap == 0
        and alibi_slopes is None
        and not return_softmax
    )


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
        print(f'QWEN_FLASH_DIRECT_OUTPUT rank={rank} unavailable: {error}', flush=True)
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
            print(f'QWEN_FLASH_DIRECT_OUTPUT rank={rank} active', flush=True)
        return result

    forward._qwen_flash_direct_output = True
    backend.dense_fwd = forward
    _install44()
    atexit.register(lambda: print(f'QWEN_FLASH_DIRECT_OUTPUT rank={rank} hits={hits}', flush=True))


def _install44():
    import inspect, textwrap
    from transformer_engine.pytorch.attention.dot_product_attention import backends as be, utils as du

    orig = be.FlashAttention.forward
    layout = du.get_qkv_layout
    rank = os.environ['RANK']
    stats = [0, 0, 0]
    src = textwrap.dedent(inspect.getsource(orig))
    old = 'x.transpose(0, 1).contiguous()'
    assert src.count(old) == 2
    ns = {}
    exec('from __future__ import annotations\n' + src.replace(old, 'x.transpose(0, 1)', 1), orig.__globals__, ns)
    fast = ns['forward']

    def ok(q, k, v):
        return (
            q.shape == (8192, 2, 32, 128)
            and k.shape == v.shape == (8192, 2, 4, 128)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and all(z.stride(-1) == 1 for z in (q, k, v))
        )

    @wraps(layout)
    def get(q, k, v, qkv_format='sbhd', inference_params=None):
        if qkv_format == 'sbhd' and inference_params is None and ok(q, k, v):
            stats[0] += 1
            return 'sbhd_sbhd_sbhd', q, k, v, 'sbhd', 'sbhd'
        return layout(q, k, v, qkv_format, inference_params)

    @wraps(orig)
    def view(self, query_layer, key_layer, value_layer, *args, **kw):
        xyz = query_layer, key_layer, value_layer
        if not ok(*xyz):
            return orig(self, *xyz, *args, **kw)
        out = fast(self, *xyz, *args, **kw)
        if not stats[1]:
            with torch.no_grad():
                ref = orig(self, *(x.contiguous() for x in xyz), *args, **kw)
                print(
                    f'MATCH44 rank={rank} shape={ref.shape} q={query_layer.stride()} v={value_layer.stride()} eq={torch.equal(ref, out)}',
                    flush=True,
                )
                assert torch.equal(ref, out)
                stats[2] += 1
        stats[1] += 1
        return out

    du.get_qkv_layout = get
    be.FlashAttention.forward = view
    atexit.register(lambda: print(f'VIEW44 rank={rank} hits={stats}', flush=True))
