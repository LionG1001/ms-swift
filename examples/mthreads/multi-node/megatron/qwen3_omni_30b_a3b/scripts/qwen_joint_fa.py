"""Joint autograd path for fixed BHSD causal MUSA FA, rotation and RMSNorm.
Use only in the verified Omni attention subgraph with exactly one QKV consumer.
"""

import atexit
import ctypes as C
import os
import torch
import triton
import triton.language as tl
from functools import lru_cache
from qwen_flash_direct_bwd import _backward, _supported
from qwen_mrope import _paired_results
from qwen_qk_rotate import _fused_norm
from qwen_runtime import VERIFY_WARMUP, physical_mps
from types import SimpleNamespace

taken = completed = verified = native = packed_calls = 0
pack_do = os.environ.get('QWEN_DOT_PACK') == '1'


@lru_cache(None)
def runtime_for_device():
    mps = physical_mps(torch.device('musa', torch.musa.current_device()))
    import hashlib
    from mate.jit.mubin.flash_attention_bwd.flash_attention_bwd_api import (_get_flash_attention_bwd_mubin_runtime,
                                                                            get_asm_dtype_from_torch_dtype,
                                                                            get_mubin_launch_function,
                                                                            render_mubin_launcher)
    from pathlib import Path

    runtime = _get_flash_attention_bwd_mubin_runtime()
    spec = runtime.get_asm_id(torch.bfloat16, True, 128, True, is_persistence=True)
    entry = runtime.resolve_kernel_entry(spec)
    path = str(runtime.resolve_kernel_path(spec))
    name = entry.kernel_name
    if (hashlib.sha256(Path(path).read_bytes()).hexdigest()
            != '5b0463219371580edf892cc7422e812307d34088acadea1ede7f5730bdaaf647'):
        raise RuntimeError('Unverified MATE causal backward kernel')
    source = render_mubin_launcher(
        'flash_attention_bwd', func_name=name, spec=spec, asm_dtype=get_asm_dtype_from_torch_dtype(torch.bfloat16))
    original = 'CHECK_DEVICE(q, t); CHECK_CONTIGUOUS(t);'
    assert source.count(original) == 1
    guard = """CHECK_DEVICE(q, t);
      }
      for (auto t : {q,k,v,dk,dv}) {
        TVM_FFI_ICHECK_EQ(t.ndim(),4);
        TVM_FFI_ICHECK_EQ(t.size(0),2);
        TVM_FFI_ICHECK_EQ(t.size(1),8192);
        TVM_FFI_ICHECK_EQ(t.size(3),128);
        TVM_FFI_ICHECK_EQ(t.stride(0),t.size(2)*8192*128);
        TVM_FFI_ICHECK_EQ(t.stride(2),8192*128);
        TVM_FFI_ICHECK_EQ(t.stride(1),128);
        TVM_FFI_ICHECK_EQ(t.stride(3),1);
      }
      TVM_FFI_ICHECK_EQ(q.size(2),32);
      TVM_FFI_ICHECK_EQ(k.size(2),4);
      TVM_FFI_ICHECK_EQ(dout.ndim(),4);
      TVM_FFI_ICHECK_EQ(dout.stride(0),4096);
      TVM_FFI_ICHECK_EQ(dout.stride(1),8192);
      TVM_FFI_ICHECK_EQ(dout.stride(2),128);
      TVM_FFI_ICHECK_EQ(dout.stride(3),1);
      for (auto t : {lse,delta,dq}) {
        CHECK_CONTIGUOUS(t);"""
    source = source.replace(original, guard)
    alias = 'omni_bhsd_v2_' + name
    if pack_do:
        source = (
            source.replace('dout.stride(0),4096', 'dout.stride(0),33554432').replace(
                'dout.stride(1),8192', 'dout.stride(1),128').replace('dout.stride(2),128', 'dout.stride(2),1048576'))
        alias = 'omni_do_bhsd_v1_' + name
    assert (source.count('double softmax_scale)') == 1
            and source.count('std::min(tile_num, properties.multiProcessorCount)') == 1)
    source = source.replace('double softmax_scale)', 'double softmax_scale, int64_t request)').replace(
        'int32_t block_num=std::min(tile_num, properties.multiProcessorCount);',
        'TVM_FFI_ICHECK(request>0 && request<=properties.multiProcessorCount); '
        'int32_t block_num=std::min(tile_num, static_cast<int32_t>(request));',
    )
    source = source.replace('run_' + name, 'run_' + alias)
    assert ('"' + name + '"') in source
    launch = get_mubin_launch_function('flash_attention_bwd', alias, source)
    op = C.CDLL(os.environ['QWEN_MATE_DELTA_LIB']).run
    op.argtypes = [C.c_void_p] * 5 + [C.c_int]
    op.restype = C.c_int
    pack = None
    if pack_do:
        pack = C.CDLL(os.environ['QWEN_MATE_DELTA_LIB']).pack
        pack.argtypes = [C.c_void_p] * 5
        pack.restype = C.c_int
    return launch, path, op, pack, mps


@triton.jit
def _reduce(X, Y, N: tl.constexpr, scheme: tl.constexpr = 1):
    row = tl.program_id(0) * N + tl.arange(0, N)
    src = (row // 1048576) * 8388608 + row % 1048576

    q = 1048576
    a = tl.load(X + src)
    b = tl.load(X + src + q)
    c = tl.load(X + src + 2 * q)
    d = tl.load(X + src + 3 * q)
    e = tl.load(X + src + 4 * q)
    f = tl.load(X + src + 5 * q)
    g = tl.load(X + src + 6 * q)
    h = tl.load(X + src + 7 * q)
    if scheme == 0:
        val = (a + c + e + g) + (b + d + f + h)
    elif scheme == 1:
        val = a + b + c + d + e + f + g + h
    elif scheme == 2:
        val = ((a + b) + (c + d)) + ((e + f) + (g + h))
    elif scheme == 3:
        val = ((a + e) + (c + g)) + ((b + f) + (d + h))
    elif scheme == 4:
        val = ((a + c) + (b + d)) + ((e + g) + (f + h))
    elif scheme == 5:
        val = (a + b + c + d) + (e + f + g + h)
    elif scheme == 6:
        val = ((a + e) + (b + f)) + ((c + g) + (d + h))
    else:
        val = ((a + b) + (e + f)) + ((c + d) + (g + h))
    tl.store(Y + row, val)


@triton.jit
def _direct(
    x,
    gamma,
    inv_rms,
    grad,
    packed_grad,
    partials,
    cos,
    sin,
    BATCH: tl.constexpr,
    HEADS: tl.constexpr,
    SS: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    BLOCK: tl.constexpr,
    INTERPRETER: tl.constexpr = False,
):
    # Omni has 16384 tokens, all row blocks are full.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 128)
    token, head = row // HEADS, row % HEADS
    if HEADS == 32:
        offset = (head // 8) * 1280 + (head % 8) * 128
    else:
        offset = head * 1280 + 1024
    dst = (token * 5120 + offset)[:, None] + col[None, :]
    src = (token // BATCH) * SS + (token % BATCH) * SB + head * SH
    half = tl.arange(0, 64)
    table = token[:, None] * 128 + half[None, :]
    base = src[:, None] + half[None, :]
    a, b = _paired_results(
        tl.load(grad + base).to(tl.bfloat16, fp_downcast_rounding='rtne').to(tl.float32),
        tl.load(grad + base + 64).to(tl.bfloat16, fp_downcast_rounding='rtne').to(tl.float32),
        tl.load(cos + table).to(tl.float32),
        tl.load(cos + table + 64).to(tl.float32),
        tl.load(sin + table).to(tl.float32),
        tl.load(sin + table + 64).to(tl.float32),
        True,
        INTERPRETER,
    )
    dy = tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (BLOCK, 128)).to(tl.float32)
    inp = tl.load(x + row[:, None] * 128 + col[None, :]).to(tl.float32)
    w = tl.load(gamma + col).to(tl.float32)
    inv = tl.load(inv_rms + row).to(tl.float32)
    norm = inp * inv[:, None]
    scaled = dy * w[None, :]
    dot = tl.sum(norm * scaled, axis=1) * (1.0 / 128)
    dx = (scaled - norm * dot[:, None]) * inv[:, None]
    tl.store(packed_grad + dst, dx.to(tl.bfloat16, fp_downcast_rounding='rtne'))
    tl.store(partials + tl.program_id(0) * 128 + col, tl.sum(dy * norm, axis=0))


@triton.jit
def _vpack(X, Y, N: tl.constexpr, scheme: tl.constexpr = 1):
    row = tl.program_id(0) * N + tl.arange(0, N)
    src = (row // 1048576) * 8388608 + row % 1048576

    q = 1048576
    a = tl.load(X + src)
    b = tl.load(X + src + q)
    c = tl.load(X + src + 2 * q)
    d = tl.load(X + src + 3 * q)
    e = tl.load(X + src + 4 * q)
    f = tl.load(X + src + 5 * q)
    g = tl.load(X + src + 6 * q)
    h = tl.load(X + src + 7 * q)
    if scheme == 0:
        val = (a + c + e + g) + (b + d + f + h)
    elif scheme == 1:
        val = a + b + c + d + e + f + g + h
    elif scheme == 2:
        val = ((a + b) + (c + d)) + ((e + f) + (g + h))
    elif scheme == 3:
        val = ((a + e) + (c + g)) + ((b + f) + (d + h))
    elif scheme == 4:
        val = ((a + c) + (b + d)) + ((e + g) + (f + h))
    elif scheme == 5:
        val = (a + b + c + d) + (e + f + g + h)
    elif scheme == 6:
        val = ((a + e) + (b + f)) + ((c + g) + (d + h))
    else:
        val = ((a + b) + (e + f)) + ((c + d) + (g + h))
    token = (row // 128) % 8192 * 2 + row // 4194304
    head = (row // 1048576) % 4
    tl.store(Y + token * 5120 + head * 1280 + 1152 + (row % 128), val)


def finish(qgrad, kgrad, dest, factors, c, s, fp32):
    results = [dest]
    for h, grad, (x, w, inv) in zip([32, 4], [qgrad, kgrad], factors):
        g = grad.transpose(0, 1)
        p = x.new_empty((16384 * h // 32, 128), dtype=torch.float32)
        fun = _direct if h == 32 and fp32 else _fused_norm
        fun[(p.size(0), )](x, w, inv, g, dest, p, c, s, 2, h, *g.stride()[:3], 32, num_warps=4, enable_fp_fusion=False)
        results.append(p.sum(0).to(w.dtype))
    return results


def joint_grad(state, dy, source):
    global verified
    q, k, v, out, lse, _ = state.saved_tensors
    xq, xk, wq, wk, iq, ik, c, s = source
    factors = [(xq, wq, iq), (xk, wk, ik)]
    if not (_supported(state, dy) and not state.deterministic and abs(state.softmax_scale - 128**-0.5) < 1e-12
            and lse.shape == (2, 32, 8192) and lse.is_contiguous() and lse.dtype == torch.float32
            and all(t.transpose(0, 1).is_contiguous()
                    for t in (dy, out)) and all(t.transpose(1, 2).is_contiguous()
                                                for t in (q, k, v)) and not any(t.data_ptr() % 16
                                                                                for t in (q, k, v, out, dy))):
        raise RuntimeError('Unexpected FA backward shape, strides or flags')
    global packed_calls
    launch, path, op, pack, mps = runtime_for_device()
    delta = torch.empty_like(lse)
    dq = torch.empty((2, 32, 8192, 128), device=q.device, dtype=torch.float32)
    dk, dv = [torch.empty_like(dq).transpose(1, 2) for _ in range(2)]
    stream = torch.musa.current_stream().musa_stream
    packed_dy = dy
    if pack is not None:
        packed_dy = torch.empty_like(q, memory_format=torch.preserve_format)
        if packed_dy.stride() != (33554432, 128, 1048576, 1):
            raise RuntimeError('Unexpected dO output strides')
        if pack(out.data_ptr(), dy.data_ptr(), delta.data_ptr(), packed_dy.data_ptr(), stream):
            raise RuntimeError('Failed to pack dO')
        if VERIFY_WARMUP and verified < 3:
            ref_delta = torch.empty_like(delta)
            if op(out.data_ptr(), dy.data_ptr(), ref_delta.data_ptr(), dq.data_ptr(), stream, 0):
                raise RuntimeError('Failed to prepare reference delta')
            if not (torch.equal(ref_delta.view(torch.int32), delta.view(torch.int32))
                    and torch.equal(packed_dy.view(torch.int16), dy.view(torch.int16))):
                raise RuntimeError('Fused dO or delta changed')
            del ref_delta
        packed_calls += 1
    elif op(out.data_ptr(), dy.data_ptr(), delta.data_ptr(), dq.data_ptr(), stream, 0):
        raise RuntimeError('Failed to prepare causal FA gradient')
    dq.zero_()
    launch(path, q, k, v, packed_dy, lse, delta, dq, dk, dv, state.softmax_scale, mps)
    del packed_dy
    dest = q.new_empty((8192, 2, 5120))
    b = torch.empty_like(k)
    _reduce[(8192, )](dk, b, 1024, num_warps=4)
    _vpack[(8192, )](dv, dest, 1024, num_warps=4)
    result = finish(dq.transpose(1, 2), b, dest, factors, c, s, True)
    if VERIFY_WARMUP and verified < 3:
        from flash_attn.backends.musa import _resolve_extension_op

        # Check the exact same MUBIN output before testing independent FA launches.
        a = dq.bfloat16().transpose(1, 2)
        t = torch.empty_like(v)
        _reduce[(8192, )](dv, t, 1024, num_warps=4)
        ref = torch.empty_like(dest)
        ref.view(8192, 2, 4, 1280)[..., 1152:].copy_(t.transpose(0, 1))
        expected = finish(a, b, ref, factors, c, s, False)
        if any(not torch.equal(u.view(torch.int16), w.view(torch.int16)) for u, w in zip(result, expected)):
            raise RuntimeError('FA output packing changed gradient bits')
        del expected, ref, dq, dk, dv
        ra, rb, rt = _backward(_resolve_extension_op('dense_bwd'), state, dy)[:3]
        changed = [int((u.view(torch.int16) != w.view(torch.int16)).sum()) for u, w in ((b, rb), (t, rt))]
        rel = float((a.float() - ra.float()).norm() / ra.float().norm().clamp_min(1e-20))
        print(f'JOINT_CHECK rank={os.environ["RANK"]} kv={changed} dq={rel}', flush=True)
        if any(changed) or not 0 <= rel < 0.001:
            raise RuntimeError('FA verification on live tensors failed')
        verified += 1
    return result


class PackedAttention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, packed, wq, wk, args, source):
        from flash_attn.flash_attn_interface import FlashAttnFunc

        slots = []
        state = SimpleNamespace(save_for_backward=lambda *t: slots.extend(t))
        y = FlashAttnFunc.forward(state, *args)
        if len(slots) != 6 or len(source) != 8:
            raise RuntimeError('Unsupported FA state')
        del state.save_for_backward
        ctx.options = vars(state)
        # Same storage and version counters, without retaining the old rotary graph.
        ctx.save_for_backward(*(v.detach() if isinstance(v, torch.Tensor) else v for v in slots + list(source)))
        return y

    @staticmethod
    def backward(ctx, dy):
        global completed
        if torch.is_grad_enabled():
            raise RuntimeError('Expected first-order FA gradients')
        saved = ctx.saved_tensors
        gradients = joint_grad(SimpleNamespace(saved_tensors=saved[:6], **ctx.options), dy, saved[6:])
        completed += 1
        return (*gradients, None, None)


def install(current):
    from flash_attn.flash_attn_interface import FlashAttnFunc

    original = FlashAttnFunc.apply

    def apply(*args, **kwargs):
        global taken, native
        state = current.get()
        if not torch.is_grad_enabled() or state is None or len(state) < 4 or not state[3]:
            return original(*args, **kwargs)
        if len(args) != 12 or kwargs or args[10] or not args[11]:
            raise RuntimeError('Unexpected FA ABI')
        packed, wq, wk, qkv = state[3]
        # A single branch owns the gradient to the projection and both norm weights.
        # Only consume the exact sequence-major views handed to this attention layer.
        if any(t.data_ptr() != u.data_ptr() or t.stride() != u.transpose(0, 1).stride()
               or t.shape != u.transpose(0, 1).shape for t, u in zip(args[:3], qkv)):
            raise RuntimeError('QKV changed before FA')
        if any(t.grad_fn is not qkv[0].grad_fn for t in qkv):
            raise RuntimeError('QKV do not have a common rotary owner')
        state[3] = None
        if native < 8:
            native += 1
            return original(*args)
        source = qkv[0].grad_fn.saved_tensors
        taken += 1
        return PackedAttention.apply(packed, wq, wk, args, source)

    FlashAttnFunc.apply = staticmethod(apply)
    if pack_do:
        atexit.register(lambda: print(f'DOT_PACK rank={os.environ["RANK"]} calls={packed_calls}', flush=True))
    atexit.register(lambda: print(
        f'JOINT_FA rank={os.environ["RANK"]} issued={taken} completed={completed} checked={verified} warmup={native}',
        flush=True,
    ))
