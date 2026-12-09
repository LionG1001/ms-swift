"""Triton on this MUSA stack: does it compile, how fast are the three little kernels the
DeepGEMM MoE path needs? One GPU:

    python3 triton_smoke_musa.py

Kernels (all bf16 in / out, fp32 inside):
  gather_rows   x_pad[r, :] = row_src[r] >= 0 ? hidden[tok[src[r]], :] : 0
  token_sum     out[t, :]    = sum_k valid[t, k] * p[t, k] * y[pos[t * TOPK + k], :]
  swiglu_bwd    dh[t, :F] = dact * (sig + g sig (1 - sig)) * u ; dh[t, F:] = dact * silu(g)
"""
import statistics
import time

import torch
import torch_musa  # noqa: F401
import triton
import triton.language as tl

dev = torch.device("musa:0")
bf16 = torch.bfloat16
T, TOPK, H, F_, M = 32768, 8, 2048, 768, 81920


@triton.jit
def gather_rows_kernel(src_ptr, tok_ptr, hid_ptr, out_ptr, R: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(src_ptr + r)
    valid = s >= 0
    s0 = tl.where(valid, s, 0)
    t = tl.load(tok_ptr + s0)
    x = tl.load(hid_ptr + t * H + cols, mask=valid, other=0.0)
    tl.store(out_ptr + r * H + cols, x)


@triton.jit
def token_sum_kernel(pos_ptr, p_ptr, valid_ptr, y_ptr, out_ptr, TOPK: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        j = t * TOPK + k
        ok = tl.load(valid_ptr + j) != 0
        p = tl.load(p_ptr + j).to(tl.float32)
        pos = tl.load(pos_ptr + j)
        pos = tl.where(ok, pos, 0)
        v = tl.load(y_ptr + pos * H + cols, mask=ok, other=0.0).to(tl.float32)
        acc += p * v
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


@triton.jit
def swiglu_bwd_kernel(gate_ptr, up_ptr, dact_ptr, dh_ptr, R: tl.constexpr, N1: tl.constexpr, F: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gate_ptr + r * F + cols).to(tl.float32)
    u = tl.load(up_ptr + r * F + cols).to(tl.float32)
    d = tl.load(dact_ptr + r * F + cols).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    sg = g * sig
    tl.store(dh_ptr + r * N1 + cols, (d * u * (sig + sg * (1.0 - sig))).to(tl.bfloat16))
    tl.store(dh_ptr + r * N1 + F + cols, (d * sg).to(tl.bfloat16))


def bench(name, fn, iters=20):
    fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); fn(); e1.record()
        torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1))
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    cpu = (time.perf_counter() - t0) / iters * 1e3
    torch.musa.synchronize()
    print(f"{name:58s} {statistics.median(ts):6.2f} ms   host {cpu:5.2f} ms", flush=True)


print("triton", triton.__version__, flush=True)
torch.manual_seed(0)
src = torch.full((M,), -1, dtype=torch.int32, device=dev)
perm = torch.randperm(M, device=dev)[:T * TOPK // 4].sort().values.to(torch.int32)
src[perm] = torch.randperm(T * TOPK, device=dev)[:perm.numel()].to(torch.int32)      # candidate index per data row
tok = (torch.arange(T * TOPK, device=dev) // TOPK).to(torch.int32)
hid = torch.randn(T, H, device=dev).to(bf16)
x_pad = torch.empty(M, H, device=dev, dtype=bf16)
pos = torch.full((T * TOPK,), M - 1, dtype=torch.int32, device=dev)
pos[src[src >= 0].long()] = torch.nonzero(src >= 0).squeeze(1).to(torch.int32)
valid = torch.zeros(T * TOPK, dtype=torch.int32, device=dev)
valid[src[src >= 0].long()] = 1
p = torch.where(valid.bool(), torch.rand(T * TOPK, device=dev), torch.zeros(1, device=dev)).to(bf16)
y = torch.randn(M, H, device=dev).to(bf16)
out = torch.empty(T, H, device=dev, dtype=bf16)

t0 = time.perf_counter()
gather_rows_kernel[(M, H // 1024)](src, tok, hid, x_pad, M, H, 1024)
torch.musa.synchronize()
print(f"gather_rows first call (compile) {time.perf_counter() - t0:.1f} s", flush=True)
t0 = time.perf_counter()
token_sum_kernel[(T, H // 1024)](pos, p, valid, y, out, TOPK, H, 1024)
torch.musa.synchronize()
print(f"token_sum first call (compile) {time.perf_counter() - t0:.1f} s", flush=True)

ref_x = torch.where((src >= 0)[:, None], hid.index_select(0, tok[src.clamp_min(0)].long()), torch.zeros(1, device=dev, dtype=bf16))
err = ((x_pad.float() - ref_x.float()).norm() / ref_x.float().norm()).item()
v = y.index_select(0, pos.long()) * p[:, None]
ref_o = v.view(T, TOPK, H).float().sum(1).to(bf16)
err_o = ((out.float() - ref_o.float()).norm() / ref_o.float().norm()).item()
print(f"gather_rows rel err {err:.2e} | token_sum rel err {err_o:.2e}", flush=True)

bench("triton gather_rows (81920 rows x 2048)", lambda: gather_rows_kernel[(M, H // 1024)](src, tok, hid, x_pad, M, H, 1024))
bench("triton token_sum  (32768 tokens x 8 x 2048)", lambda: token_sum_kernel[(T, H // 1024)](pos, p, valid, y, out, TOPK, H, 1024))
bench("torch   gather (index_select + where)", lambda: torch.where((src >= 0)[:, None], hid.index_select(0, tok[src.clamp_min(0)].long()), torch.zeros(1, device=dev, dtype=bf16)))
bench("torch   token_sum (index_select all + view sum)", lambda: (y.index_select(0, pos.long()) * p[:, None]).view(T, TOPK, H).sum(1))

h = torch.randn(M, 2 * F_, device=dev).to(bf16)
gate, up = h[:, :F_].contiguous(), h[:, F_:].contiguous()
dact = torch.randn(M, F_, device=dev).to(bf16)
dh = torch.empty(M, 2 * F_, device=dev, dtype=bf16)
BLK = 256                                       # must be a power of two that divides F = 768
t0 = time.perf_counter()
swiglu_bwd_kernel[(M, F_ // BLK)](gate, up, dact, dh, M, 2 * F_, F_, BLK)
torch.musa.synchronize()
print(f"swiglu_bwd first call (compile) {time.perf_counter() - t0:.1f} s", flush=True)
gf, uf = gate.float(), up.float()
sig = torch.sigmoid(gf)
ref_dh = torch.cat([dact.float() * uf * (sig + gf * sig * (1 - sig)), dact.float() * (gf * sig)], dim=1).to(bf16)
print(f"swiglu_bwd rel err {((dh.float() - ref_dh.float()).norm() / ref_dh.float().norm()).item():.2e}", flush=True)
bench("triton swiglu_bwd (81920 x 768)", lambda: swiglu_bwd_kernel[(M, F_ // BLK)](gate, up, dact, dh, M, 2 * F_, F_, BLK))
bench("torch   swiglu_bwd (silu/mul autograd-style pieces)", lambda: torch.cat([dact.float() * uf * (sig + gf * sig * (1 - sig)), dact.float() * (gf * sig)], dim=1).to(bf16))
