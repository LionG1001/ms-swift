"""Two operations the DeepGEMM MoE path relies on, each against an fp32 reference on MUSA:
  1. a bf16 product with a broadcast [M, 1] operand, and its gradients
  2. index_select with an int32 index vector (torch requires int64; what does MUSA do?)
    python3 probe_mul_indexselect.py
"""
import torch
import torch_musa  # noqa: F401

dev = torch.device("musa:0")
bf = torch.bfloat16
torch.manual_seed(0)
M, F = 20480, 768


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


for name, dt in (("bf16", bf), ("fp32", torch.float32)):
    act = (torch.randn(M, F, device=dev) * 0.5).to(dt).requires_grad_()
    p = (torch.rand(M, device=dev) * 0.3).to(dt).requires_grad_()
    g = torch.randn(M, F, device=dev).to(dt)
    (act * p[:, None]).backward(g)
    act_f = act.detach().float().requires_grad_(); p_f = p.detach().float().requires_grad_()
    (act_f * p_f[:, None]).backward(g.float())
    print(f"[{name}] broadcast product: d_act rel {rel(act.grad, act_f.grad):.2e}, d_p rel {rel(p.grad, p_f.grad):.2e}; "
          f"finite {bool(act.grad.isfinite().all() and p.grad.isfinite().all())}", flush=True)
    # the same through an extra elementwise product on the far side (as in act_p -> GEMM -> grad)
    act2 = (torch.randn(M, F, device=dev) * 0.5).to(dt).requires_grad_()
    p2 = (torch.rand(M, device=dev) * 0.3).to(dt).requires_grad_()
    w = (torch.randn(F, F, device=dev) * 0.02).to(dt)
    y = (act2 * p2[:, None]) @ w
    y.backward(g)
    ref_a = act2.detach().float().requires_grad_(); ref_p = p2.detach().float().requires_grad_()
    ((ref_a * ref_p[:, None]) @ w.float()).backward(g.float())
    print(f"[{name}] product -> matmul: d_act rel {rel(act2.grad, ref_a.grad):.2e}, d_p rel {rel(p2.grad, ref_p.grad):.2e}", flush=True)

src = torch.randn(65536, device=dev, requires_grad=True)
idx32 = torch.randint(0, 65536, (65536,), device=dev, dtype=torch.int32)
idx64 = idx32.long()
out32 = torch.index_select(src, 0, idx32)
out64 = torch.index_select(src, 0, idx64)
print(f"index_select int32 vs int64 forward rel {rel(out32, out64):.2e}", flush=True)
torch.randn_like(out32)
gz = torch.randn(65536, device=dev)
out32.backward(gz)
out64.backward(gz)
print(f"index_select backward: int32-index grad rel {rel(src.grad, torch.zeros_like(src)) if False else float(src.grad.abs().max()):.3g} (max |g|); "
      f"int32 forward exact: {bool((out32 == out64).all().item())}", flush=True)
