"""Minimal check of the _FusedGather autograd Function on its own."""
import torch

import qwen_pad_kernel as K

dev = "musa"
T, H, R = 64, 256, 96
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16, requires_grad=True)
token = torch.randint(0, T, (R,), device=dev, dtype=torch.int64)
out = torch.empty(R, H, dtype=torch.bfloat16, device=dev)

y = K._FusedGather.apply(hidden, token, out)
print("y.requires_grad:", y.requires_grad, "| grad_fn:", type(y.grad_fn).__name__ if y.grad_fn else None)
y.float().pow(2).sum().backward()
print("hidden.grad is None:", hidden.grad is None)
if hidden.grad is not None:
    ref = hidden.detach().index_select(0, token).float().pow(2).sum()
    gref = torch.zeros_like(hidden, dtype=torch.float32)
    gref.index_add_(0, token, (2 * hidden.detach().index_select(0, token)).float())
    d = (hidden.grad.float() - gref).abs().max().item()
    print(f"grad max|diff| vs index_add reference: {d:.6f}  (ref max {gref.abs().max().item():.3f})")
