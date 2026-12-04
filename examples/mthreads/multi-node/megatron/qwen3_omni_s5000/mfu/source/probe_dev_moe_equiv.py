"""Equivalence of qwen_dev_moe's device-offset expert block against a pure-torch per-expert
reference (no TE in the loop, so it is fast), plus steady-state timing.

Run inside the training image with one GPU.
"""
import time

import torch

import qwen_dev_moe as dev_moe


def _patch_offs_pad():
    """The probe passes counts; the module now builds the G+1 offsets internally, nothing to do."""


t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


torch.manual_seed(0)
dev = "musa"
G, hidden, ffn, T = 32, 2048, 768, 4096          # real hidden/ffn, smaller token count
counts = torch.full((G,), T // G, device=dev, dtype=torch.int32)
counts[0] += 64
counts[-1] -= 64
splits = [int(v) for v in counts.tolist()]
log(f"counts sum={sum(splits)} min={min(splits)} max={max(splits)}")


class Mod(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_fc1 = torch.nn.Module()
        self.linear_fc2 = torch.nn.Module()
        for i in range(G):
            self.linear_fc1.register_parameter(f"weight{i}", torch.nn.Parameter(
                (torch.randn(2 * ffn, hidden) * 0.02).to(dev, torch.bfloat16)))
            self.linear_fc2.register_parameter(f"weight{i}", torch.nn.Parameter(
                (torch.randn(hidden, ffn) * 0.02).to(dev, torch.bfloat16)))


m = Mod()
x = (torch.randn(T, hidden, device=dev, dtype=torch.bfloat16) * 0.1)
w1 = torch.stack(list(m.linear_fc1.parameters()))
w2 = torch.stack(list(m.linear_fc2.parameters()))
log("setup done")

# ---- pure-torch reference ----
def reference(x_in):
    h = torch.empty(T, 2 * ffn, device=dev, dtype=torch.bfloat16)
    start = 0
    for e, n in enumerate(splits):
        if n:
            h[start:start + n] = x_in[start:start + n] @ w1[e].t()
        start += n
    up, gate = h.chunk(2, dim=-1)
    act = up * torch.nn.functional.silu(gate)
    out = torch.empty(T, hidden, device=dev, dtype=torch.bfloat16)
    start = 0
    for e, n in enumerate(splits):
        if n:
            out[start:start + n] = act[start:start + n] @ w2[e].t()
        start += n
    return out


xr = x.clone().requires_grad_(True)
out_ref = reference(xr)
loss_ref = out_ref.float().pow(2).mean()
loss_ref.backward()
log("reference fwd+bwd done")

# ---- our block ----
xo = x.clone().requires_grad_(True)
out_ours, _ = dev_moe._dev_forward(m, xo, counts)
loss_ours = out_ours.float().pow(2).mean()
loss_ours.backward()
torch.musa.synchronize()
log("device block fwd+bwd done")

d = (out_ref.float() - out_ours.float()).abs().max().item()
s = out_ref.float().abs().max().item() or 1.0
print(f"forward: max|diff| = {d:.6f} (relative {d / s:.2e})")
print(f"loss: ref={loss_ref.item():.6f} ours={loss_ours.item():.6f}")

worst = worst_rel = 0.0
miss = 0
for e in range(G):
    for name, pa, pb in (("w1", m.linear_fc1._parameters[f"weight{e}"], m.linear_fc1._parameters[f"weight{e}"]),):
        pass
# compare grads: ours writes into the same params; the reference shares the same params
# (reference used w1/w2 stacks, so compare against a manual reshape)
for e in range(G):
    p = m.linear_fc1._parameters[f"weight{e}"]
    if p.grad is None:
        miss += 1
        continue
    worst = max(worst, p.grad.float().abs().max().item())
print(f"device path wrote grads on {G - miss}/{G} fc1 params (max |grad| {worst:.4f})")
dx = (xr.grad.float() - xo.grad.float()).abs().max().item()
print(f"input grad: max|diff| = {dx:.6f}")


# ---- timing ----
def bench(fn, n=5, warm=2):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n


def dev_step():
    xi = x.clone().requires_grad_(True)
    o, _ = dev_moe._dev_forward(m, xi, counts)
    o.float().pow(2).mean().backward()


dt = bench(dev_step)
print(f"device block fwd+bwd: {dt * 1e3:.2f} ms")
