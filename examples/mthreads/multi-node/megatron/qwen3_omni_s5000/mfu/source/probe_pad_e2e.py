"""End-to-end check of the fused padded path: fused dispatch + per-token combine kernel.

Compares against the exact-count reference (TE grouped linear with true splits + manual combine)
for the forward output and the hidden-input gradient, over several calls with drifting routing.
Also reports how many pairs were dropped by the capacities (must be 0 for the lists to be dense).
"""
import time

import torch
import transformer_engine.pytorch as te

import qwen_pad_kernel as K

dev = "musa"
G, H, FFN = 32, 2048, 768
T = 32768
torch.manual_seed(0)

logits = torch.randn(T, G, device=dev) + torch.linspace(1.5, -1.5, G, device=dev)
routing = torch.zeros(T, G, device=dev, dtype=torch.int32)
routing.scatter_(1, torch.topk(logits, 2, dim=-1).indices, 1)
probs = (torch.softmax(logits, -1) * routing).to(torch.bfloat16)
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.1
fc1 = te.GroupedLinear(G, H, 2 * FFN, params_dtype=torch.bfloat16, bias=False).to(dev)
fc2 = te.GroupedLinear(G, FFN, H, params_dtype=torch.bfloat16, bias=False).to(dev)


def experts(x, splits):
    h = fc1(x, splits)
    up, gate = h.chunk(2, dim=-1)
    return fc2(up * torch.nn.functional.silu(gate), splits)


def exact(routing_i, probs_i, x):
    counts = [int(v) for v in routing_i.sum(0).tolist()]
    order = torch.argsort((routing_i == 0).to(torch.int32), dim=0, stable=True)
    tokens = torch.cat([order[: n, e] for e, n in enumerate(counts)])
    pp = torch.cat([probs_i[order[: n, e], e] for e, n in enumerate(counts)])
    out = experts(x.index_select(0, tokens), counts)
    acc = torch.zeros(T, H, device=dev, dtype=torch.float32)
    acc.index_add_(0, tokens, (out * pp.unsqueeze(-1)).float())
    return acc.to(torch.bfloat16)


def padded(routing_i, probs_i, x, growth=1.10):
    counts = [int(v) for v in routing_i.sum(0).tolist()]
    caps = [((int(c * growth) + 16 + 7) // 8) * 8 for c in counts]
    caps_dev = torch.tensor(caps, device=dev, dtype=torch.int64)
    offsets = torch.cumsum(caps_dev, 0) - caps_dev
    R = int(sum(caps))
    xp, prob_row, token, starts, rows, _ = K.fused_dispatch_into(
        routing_i.to(torch.int8), probs_i, x, caps_dev, offsets, R)
    dropped = int((prob_row == 0).sum().item()) - (R - int(routing_i.sum().item()))
    out = experts(xp, caps)
    return K.token_combine(out, starts, rows, prob_row, token, T), dropped, caps


worst_f = worst_g = 0.0
for step in range(5):
    r_i, p_i = routing, probs
    if step:
        t = torch.randint(0, T, (2048,), device=dev)
        r_i = routing.clone()
        r_i[t] = 0
        r_i[t, torch.randint(0, G, (2048,), device=dev)] = 1
        p_i = probs * r_i
    x_ref = hidden.clone().requires_grad_(True)
    ref = exact(r_i, p_i, x_ref)
    ref.float().pow(2).mean().backward()
    x_g = hidden.clone().requires_grad_(True)
    got, dropped, caps = padded(r_i, p_i, x_g)
    got.float().pow(2).mean().backward()
    torch.musa.synchronize()
    df = (ref.float() - got.float()).abs().max().item()
    dg = (x_ref.grad.float() - x_g.grad.float()).abs().max().item()
    rel = dg / max(x_ref.grad.float().abs().max().item(), 1e-6)
    worst_f, worst_g = max(worst_f, df), max(worst_g, rel)
    print(f"call {step}: dropped={dropped} padded={sum(caps)} real={int(r_i.sum())} "
          f"fwd max|diff|={df:.5f} grad rel={rel:.2e} finite={bool(torch.isfinite(got).all())}")
print(f"worst forward {worst_f:.5f} | worst grad rel {worst_g:.2e}")


def gpu_ms(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n


caps = [((int(c * 1.1) + 23) // 8) * 8 for c in routing.sum(0).tolist()]
caps_dev = torch.tensor(caps, device=dev, dtype=torch.int64)
offsets = torch.cumsum(caps_dev, 0) - caps_dev
R = int(sum(caps))
xp, prob_row, token, starts, rows, _ = K.fused_dispatch_into(routing.to(torch.int8), probs, hidden, caps_dev, offsets, R)
eo = experts(xp, caps)
t_disp = gpu_ms(lambda: K.fused_dispatch_into(routing.to(torch.int8), probs, hidden, caps_dev, offsets, R))
t_comb = gpu_ms(lambda: K.token_combine(eo, starts, rows, prob_row, token, T))
t_old = gpu_ms(lambda: torch.zeros(T, H, device=dev, dtype=torch.bfloat16).index_add_(0, token, eo * prob_row.unsqueeze(-1)))
print(f"GPU time: fused dispatch {t_disp:.2f} ms | per-token combine {t_comb:.2f} ms | old scaled+index_add {t_old:.2f} ms")
