"""Preserve the native TE normalization and paired rotation. Only change the split copy."""
import atexit
import os
import torch
import triton
import triton.language as tl
from qwen_flat_qk import _normalize
from qwen_runtime import VERIFY_WARMUP


@triton.jit
def _split_qkv(x, q, k, v, Z: tl.constexpr, V: tl.constexpr):
    group = tl.program_id(0) * Z + tl.arange(0, Z)
    col = tl.arange(0, 1024)
    val = tl.load(x + group[:, None] * 1280 + col[None, :])
    tl.store(q + group[:, None] * 1024 + col[None, :], val)
    tail = tl.arange(0, 128)
    kk = tl.load(x + group[:, None] * 1280 + 1024 + tail[None, :])
    tl.store(k + group[:, None] * 128 + tail[None, :], kk)
    if V:
        vv = tl.load(x + group[:, None] * 1280 + 1152 + tail[None, :])
        dst = ((group // 4 % 2 * 4 + group % 4) * 8192 + group // 8) * 128
        tl.store(v + dst[:, None] + tail[None, :], vv)


def split(x, z, n, copy_v):
    assert x.shape == (8192, 2, 5120) and x.dtype == torch.bfloat16 and x.is_contiguous()
    q = x.new_empty((524288, 128))
    k = x.new_empty((65536, 128))
    if copy_v:
        v = x.new_empty((2, 4, 8192, 128))
    else:
        v = x.view(8192, 2, 4, 1280)[..., 1152:].permute(1, 2, 0, 3).contiguous()
    _split_qkv[(65536 // z, )](x, q, k, v, z, copy_v, num_warps=n)
    return q, k, v.permute(2, 0, 1, 3)


def qkv(x, wq, wk, eps, z, n, copy_v):
    q, k, v = split(x, z, n, copy_v)
    out_q, iq = _normalize(q, wq, eps)
    out_k, ik = _normalize(k, wk, eps)
    return (out_q.view(8192, 2, 32, 128), out_k.view(8192, 2, 4, 128), v), (q, k, wq, wk, iq, ik)


_seen = 0
_checked = 0


@atexit.register
def report():
    print(f"PREPACK rank={os.environ['RANK']} calls={_seen} checks={_checked}", flush=True)


def run(x, wq, wk, eps, reference):
    global _seen, _checked
    values, saved = qkv(x, wq, wk, eps, 1, 4, True)
    _seen += 1
    if VERIFY_WARMUP and _checked < 4:
        expected, prior = reference(x, wq, wk, eps)
        for a, b in zip(values + saved, expected + prior, strict=True):
            if (a.shape != b.shape or a.stride() != b.stride() or a.dtype != b.dtype
                    or not torch.equal(a.view(torch.int16), b.view(torch.int16))):
                raise RuntimeError('QKV split disagrees with the TE reference')
        _checked += 1
    return values, saved
