"""Use native BHSD gradient buffers for Omni's dense BF16 attention."""

import atexit
import os
import torch
from functools import wraps


def _supported(ctx, upstream):
    q, k, v, output, _, _ = ctx.saved_tensors
    return (q.device.type == 'musa' and q.shape == output.shape == upstream.shape == (2, 8192, 32, 128)
            and k.shape == v.shape == (2, 8192, 4, 128)
            and all(tensor.device == q.device and tensor.dtype == torch.bfloat16 and tensor.stride(-1) == 1
                    for tensor in (q, k, v, upstream)) and ctx.causal and ctx.dropout_p == 0
            and ctx.window_size in ((-1, -1), (-1, 0)) and ctx.softcap == 0 and ctx.alibi_slopes is None)


def _backward(operation, ctx, upstream):
    q, k, v, output, lse, rng = ctx.saved_tensors
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    dq, dk, dv = (torch.empty_like(tensor, memory_format=torch.contiguous_format) for tensor in (q, k, v))
    if not getattr(_backward, 'reported',False):
        print(f"STRIDE36 rank={os.environ['RANK']} out={output.stride()} dy={upstream.stride()}",flush=True)
        _backward.reported=True
    gradients = operation(
        upstream.transpose(1, 2),
        q,
        k,
        v,
        output.transpose(1, 2),
        lse.contiguous(),
        dq,
        dk,
        dv,
        ctx.alibi_slopes,
        ctx.dropout_p,
        ctx.softmax_scale,
        ctx.causal,
        *ctx.window_size,
        ctx.softcap,
        ctx.deterministic,
        rng,
        None,
    )
    return (*(gradient.transpose(1, 2) for gradient in gradients), *([None] * 9))


def install():
    _install37()
    rank = os.environ.get('RANK', '?')
    try:
        from flash_attn.backends.musa import _resolve_extension_op
        from flash_attn.flash_attn_interface import FlashAttnFunc

        native_backward = _resolve_extension_op('dense_bwd')
    except (ImportError, AttributeError, RuntimeError) as error:
        print(f"QWEN_FLASH_DIRECT_BWD rank={rank} unavailable: {error}", flush=True)
        return

    original = FlashAttnFunc.backward
    if getattr(original, '_qwen_flash_direct_bwd', False):
        return
    hits = 0

    @wraps(original)
    def backward(ctx, upstream, *args):
        nonlocal hits
        if (upstream is None or torch.is_grad_enabled() or len(ctx.saved_tensors) != 6
                or not _supported(ctx, upstream)):
            return original(ctx, upstream, *args)
        gradients = _backward(native_backward, ctx, upstream)
        hits += 1
        if hits == 1:
            print(f"QWEN_FLASH_DIRECT_BWD rank={rank} active", flush=True)
        return gradients

    backward._qwen_flash_direct_bwd = True
    FlashAttnFunc.backward = staticmethod(backward)
    atexit.register(lambda: print(f"QWEN_FLASH_DIRECT_BWD rank={rank} hits={hits}", flush=True))

import torch,triton,triton.language as tl
@triton.jit
def _rmsjoint(X,D,S,W,Y,P,B:tl.constexpr):
    pid=tl.program_id(0);r=pid*B+tl.arange(0,B);c=tl.arange(0,128);i=r[:,None]*128+c[None,:]
    inv=tl.load(S+r).to(tl.float32)
    z=tl.load(X+i).to(tl.float32)*inv[:,None]
    g=tl.load(D+i).to(tl.float32)
    a=g*tl.load(W+c).to(tl.float32)[None,:]
    avg=tl.sum(z*a,1)*(1./128.)
    tl.store(Y+i,(a-z*avg[:,None])*inv[:,None])
    tl.store(P+pid*128+c,tl.sum(z*g,0))
@triton.jit
def _rmslast(P,Y,N:tl.constexpr,K:tl.constexpr):
    c=tl.program_id(0)*K+tl.arange(0,K)
    a=tl.full([128,K],0,tl.float32)
    for j in range(N//128):
        r=j*128+tl.arange(0,128)
        a+=tl.load(P+r[:,None]*128+c[None,:])
    tl.store(Y+c,tl.sum(a,0))
def joint(d,x,s,w,b,nw):
    n=x.shape[0]//b;dx=torch.empty_like(x);dw=torch.empty_like(w);p=x.new_empty((n,128),dtype=torch.float32)
    _rmsjoint[(n,)](x,d,s,w,dx,p,b,num_warps=nw)
    _rmslast[(32,)](p,dw,n,4,num_warps=4)
    return dx,dw

def _install37():
    import transformer_engine.pytorch.ops.basic.rmsnorm as op
    original=op.rmsnorm_bwd
    count=[0,0]
    def old(d,x,s,w,margin,zero):
        if not (x.shape==(16384,2048) and not zero and d.shape==x.shape and w.shape==(2048,) and x.dtype==d.dtype==w.dtype==torch.bfloat16 and s.dtype==torch.float32 and s.numel()==16384 and all(t.is_contiguous() for t in (x,d,s,w))):
            return original(d,x,s,w,margin,zero)
        dx,dw=wide38(d,x,s,w,32,4)
        if count[0]<4:
            rx,rw=original(d,x,s,w,margin,zero)
            assert (dx.dtype,dw.dtype)==(rx.dtype,rw.dtype)
            num=den=0.
            for a,b in zip(dx.split(2048),rx.split(2048)):
                num+=(a.float()-b.float()).square().sum().item();den+=b.float().square().sum().item()
            err=(num/max(den,1e-30))**0.5
            ew=((dw.float()-rw.float()).norm()/rw.float().norm().clamp_min(1e-30)).item()
            print(f"WIDE38 rank={rank} idx={count[0]} dx={err} dw={ew}",flush=True)
            assert err<0.001 and ew<0.005
            count[1]+=1
        count[0]+=1
        return dx,dw
    atexit.register(lambda:print(f"WIDE38 rank={rank} hits={count}",flush=True))
    hits=[0,0];rank=int(os.environ['RANK'])
    def apply(d,x,s,w,margin,zero):
        if not (x.shape in ((524288,128),(65536,128)) and not zero and d.shape==x.shape and w.shape==(128,) and x.dtype==d.dtype==w.dtype==torch.bfloat16 and s.dtype==torch.float32 and s.numel()==x.shape[0] and all(t.is_contiguous() for t in (x,d,s,w))):
            return old(d,x,s,w,margin,zero)
        j=int(x.shape[0]==65536)
        dx,dw=joint(d,x,s,w,32,4)
        if not hits[j]:
            rx,rw=old(d,x,s,w,margin,zero)
            assert (dx.dtype,dw.dtype)==(rx.dtype,rw.dtype)
            num=den=0.
            for a,b in zip(dx.split(8192),rx.split(8192)):
                num+=(a.float()-b.float()).square().sum().item();den+=b.float().square().sum().item()
            err=(num/max(den,1e-30))**0.5
            ew=((dw.float()-rw.float()).norm()/rw.float().norm().clamp_min(1e-30)).item()
            print(f"NORM37 rank={rank} part={j} dx={err} dw={ew}",flush=True)
            assert err<0.001 and ew<0.005
        hits[j]+=1
        return dx,dw
    op.rmsnorm_bwd=apply
    import transformer_engine.pytorch.module.layernorm_linear as ln
    class LocalTex:
        def __init__(self,impl):self.impl=impl
        def __getattr__(self,name):return getattr(self.impl,name)
        def rmsnorm_bwd(self,d,x,s,w,margin,zero):
            if not (d.numel()==x.numel()==33554432 and x.shape[-1]==w.numel()==2048 and s.numel()==16384 and not zero and d.dtype==x.dtype==w.dtype==torch.bfloat16 and s.dtype==torch.float32 and all(t.is_contiguous() for t in (d,x,s,w))):
                other[2]+=1
                if other[2]==1:print(f"MISS38 rank={rank} x={x.shape} d={d.shape} w={w.shape} s={s.shape} strides={d.stride(),x.stride()} types={d.dtype,x.dtype,w.dtype,s.dtype}",flush=True)
                return self.impl.rmsnorm_bwd(d,x,s,w,margin,zero)
            dx,dw=wide38(d.view(-1,2048),x.view(-1,2048),s,w,32,4)
            dx=dx.view_as(x)
            if other[0]<4:
                rx,rw=self.impl.rmsnorm_bwd(d,x,s,w,margin,zero)
                assert (dx.shape,dw.shape,dx.dtype,dw.dtype)==(rx.shape,rw.shape,rx.dtype,rw.dtype)
                num=den=0.
                for a,b in zip(dx.view(-1).split(2097152),rx.view(-1).split(2097152)):
                    num+=(a.float()-b.float()).square().sum().item();den+=b.float().square().sum().item()
                err=(num/max(den,1e-30))**0.5
                ew=((dw.float()-rw.float()).norm()/rw.float().norm().clamp_min(1e-30)).item()
                print(f"PROJ38 rank={rank} idx={other[0]} dx={err} dw={ew}",flush=True)
                assert err<0.001 and ew<0.005
                other[1]+=1
            other[0]+=1
            return dx,dw
    other=[0,0,0]
    ln.tex=LocalTex(ln.tex)
    atexit.register(lambda:print(f"PROJ38 rank={rank} hits={other}",flush=True))
    atexit.register(lambda:print(f"NORM37 rank={rank} hits={hits}",flush=True))

import torch,triton,triton.language as tl
@triton.jit
def _wide38(X,D,S,W,Y,P,B:tl.constexpr):
    pid=tl.program_id(0);c=tl.arange(0,2048)
    w=tl.load(W+c).to(tl.float32)
    dw=tl.full((2048,),0,tl.float32)
    for j in range(0,B):
        r=pid+j*(16384//B);i=r*2048+c
        inv=tl.load(S+r).to(tl.float32)
        z=tl.load(X+i).to(tl.float32)*inv
        g=tl.load(D+i).to(tl.float32)
        a=g*w
        avg=tl.sum(z*a,0)*(1./2048.)
        tl.store(Y+i,(a-z*avg)*inv)
        dw+=z*g
    tl.store(P+pid*2048+c,dw)
@triton.jit
def _widelast(P,Y,N:tl.constexpr,K:tl.constexpr):
    c=tl.program_id(0)*K+tl.arange(0,K)
    a=tl.full([32,K],0,tl.float32)
    for j in range(N//32):
        r=j*32+tl.arange(0,32)
        a+=tl.load(P+r[:,None]*2048+c[None,:])
    tl.store(Y+c,tl.sum(a,0))
def wide38(d,x,s,w,b,nw):
    n=x.shape[0]//b;dx=torch.empty_like(x);dw=torch.empty_like(w);p=x.new_empty((n,2048),dtype=torch.float32)
    _wide38[(n,)](x,d,s,w,dx,p,b,num_warps=nw)
    _widelast[(128,)](p,dw,n,16,num_warps=4)
    return dx,dw
