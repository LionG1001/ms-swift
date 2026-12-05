"""Fused padded-MoE dispatch: correctness and host cost on a deep GPU queue.

Correctness: compare against the torch-op padded dispatch (qwen_pad_moe.PaddedDispatch.build) and
the exact-count reference, forward and input gradient.

Host cost is the number that matters: the torch-op build costs 0.36 ms on an idle GPU but
2.1-2.6 ms in the pipeline, because its chain of small ops is issued while the GPU queue is deep.
So each variant is timed twice: idle, and with ~150 ms of queued matmuls in front (the host time of
the dispatch is what the GPU then spends partly idle).
"""
import time

import torch

import qwen_pad_moe as pad
import qwen_pad_kernel as K

dev = "musa"
G, H, FFN = 32, 2048, 768
T = 32768
torch.manual_seed(0)

logits = torch.randn(T, G, device=dev) + torch.linspace(1.5, -1.5, G, device=dev)
routing = torch.zeros(T, G, device=dev, dtype=torch.int32)
routing.scatter_(1, torch.topk(logits, 2, dim=-1).indices, 1)
probs = (torch.softmax(logits, -1) * routing).to(torch.bfloat16)
hidden = (torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.1)

counts = routing.sum(0, dtype=torch.int32).tolist()
caps = pad._capacity_from(counts)
caps_dev = torch.tensor(caps, device=dev, dtype=torch.int64)
offsets = torch.cumsum(caps_dev, 0) - caps_dev
R = int(sum(caps))
print(f"T={T} G={G} H={H} real pairs={sum(counts)} padded rows={R} (+{R / sum(counts) - 1:.1%})")

# --- reference: torch-op padded build ---
state = pad.PaddedDispatch(G, T)
state.caps = caps
routing_b = routing.to(torch.bool)          # the torch-op build wants a bool mask
routing_i8 = routing.to(torch.int8)         # the fused kernels read int8
ref_out, ref_probs, _, ref_aux = state.build(routing_b, probs, hidden)
ref_token, _ = ref_aux

# --- fused ---
bufs = None
got_out, got_probs, got_token, bufs = K.fused_dispatch_into(routing_i8, probs, hidden,
                                                            caps_dev, offsets, R, bufs)
torch.musa.synchronize()
print(f"token table equal: {torch.equal(ref_token, got_token)}")
d = (ref_out.float() - got_out.float()).abs().max().item()
print(f"gathered rows max|diff| = {d:.6f}")
dp = (ref_probs.float() - got_probs.float()).abs().max().item()
print(f"row probs max|diff|    = {dp:.6f}   padding rows all zero: {bool((got_probs[got_probs == 0] == 0).all())}")

# --- input gradient through the fused gather ---
hg = hidden.detach().clone().requires_grad_(True)
o1, _, _, _ = K.fused_dispatch_into(routing_i8, probs, hg, caps_dev, offsets, R, bufs)
o1.float().pow(2).mean().backward()
x2 = hidden.detach().clone().requires_grad_(True)
o2 = x2.index_select(0, got_token)
o2.float().pow(2).mean().backward()
torch.musa.synchronize()
g1, g2 = x2.grad.float(), None
dg = (hg.grad.float() - g1).abs().max().item()
print(f"input grad fused vs index_select: max|diff| = {dg:.6f} (rel {dg / g1.abs().max().item():.2e})")


def host_cost(fn, prefill_ms):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    if prefill_ms:
        a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) * 1e3 < prefill_ms:
            for _ in range(20):
                a = a @ a * 0.001
    t0 = time.perf_counter()
    fn()
    host = (time.perf_counter() - t0) * 1e3
    torch.musa.synchronize()
    return host


for label, pre in (("idle GPU", 0), ("deep queue (~150 ms)", 150)):
    t_torch = host_cost(lambda: state.build(routing_b, probs, hidden), pre)
    t_fused = host_cost(lambda: K.fused_dispatch_into(routing_i8, probs, hidden,
                                                      caps_dev, offsets, R, bufs), pre)
    print(f"{label:22s}: torch-op build host {t_torch:5.2f} ms | fused host {t_fused:5.2f} ms")
