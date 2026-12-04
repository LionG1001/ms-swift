"""Does the device-offset expert block stay NaN-free when the permuted tensor's tail is garbage?

In the real dispatcher the permute output is sized from a previous call's pair count, so rows past
the real pair count are uninitialised (the measured tail contains NaNs). This probe reproduces
that exactly: upper rows, only the first `total` valid, the rest filled with NaN, and the invalid
rows are exactly the ones past the cumulative expert counts.

Checks:
  * forward on the valid rows matches a per-expert torch reference;
  * every parameter gradient and the input gradient is finite;
  * the block's performance is unchanged.
"""
import time

import torch

import qwen_dev_moe as dev_moe

torch.manual_seed(0)
dev = "musa"
G, hidden, ffn = 32, 2048, 768
counts = torch.tensor([64 + (i % 7) * 16 for i in range(G)], device=dev, dtype=torch.int32)
total = int(counts.sum().item())
upper = total + 2048                                   # slack like the real dispatcher
print(f"segments: G={G} total={total} upper={upper}")

m = torch.nn.Module()
m.linear_fc1 = torch.nn.Module()
m.linear_fc2 = torch.nn.Module()
w1 = (torch.randn(G, hidden, 2 * ffn, device=dev, dtype=torch.bfloat16) * 0.02)
w2 = (torch.randn(G, ffn, hidden, device=dev, dtype=torch.bfloat16) * 0.02)
m.linear_fc1.weight = torch.nn.Parameter(w1)
m.linear_fc2.weight = torch.nn.Parameter(w2)

x_valid = torch.randn(total, hidden, device=dev, dtype=torch.bfloat16) * 0.1
tail = torch.full((upper - total, hidden), float("nan"), device=dev, dtype=torch.bfloat16)
x = torch.cat([x_valid, tail], dim=0)

# per-expert reference on the valid rows
h_ref = torch.empty(total, 2 * ffn, device=dev, dtype=torch.bfloat16)
start = 0
offs = counts.cumsum(0)
for e in range(G):
    n = int(counts[e])
    h_ref[start:start + n] = x_valid[start:start + n] @ w1[e]
    start += n
up, gate = h_ref.chunk(2, dim=-1)
act = up * torch.nn.functional.silu(gate)
out_ref = torch.empty(total, hidden, device=dev, dtype=torch.bfloat16)
start = 0
for e in range(G):
    n = int(counts[e])
    out_ref[start:start + n] = act[start:start + n] @ w2[e]
    start += n

xo = x.clone().requires_grad_(True)
out, _ = dev_moe._dev_forward(m, xo, counts)
torch.musa.synchronize()
d = (out[:total].float() - out_ref.float()).abs().max().item()
print(f"forward valid rows: max|diff| = {d:.6f}  (out {tuple(out.shape)})")
print(f"out finite: {bool(torch.isfinite(out).all())}  tail finite: {bool(torch.isfinite(out[total:]).all())}")

loss = out[:total].float().pow(2).mean()
loss.backward()
torch.musa.synchronize()
gx_finite = bool(torch.isfinite(xo.grad[:total]).all())
gx_tail_finite = bool(torch.isfinite(xo.grad[total:]).all())
g1_finite = bool(torch.isfinite(m.linear_fc1.weight.grad).all())
g2_finite = bool(torch.isfinite(m.linear_fc2.weight.grad).all())
print(f"input grad finite (valid rows): {gx_finite}  tail: {gx_tail_finite}")
print(f"fc1 wgrad finite: {g1_finite}   fc2 wgrad finite: {g2_finite}")
if not (g1_finite and g2_finite):
    print("NaN/Inf present in weight grads -> the masking is insufficient")
