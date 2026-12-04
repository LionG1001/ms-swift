"""End-to-end timing of torch._grouped_mm forward+backward at the real MoE shapes,
against the per-expert mublas loop and the Triton wgrad kernel from probe_triton_wgrad.py.

Run inside the training image with one GPU.
"""
import time

import torch

dev = "musa"
T, G = 16384, 32
SHAPES = (("fc1", 2048, 1536), ("fc2", 768, 2048))


def bench(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n


counts = torch.full((G,), T // G, device=dev, dtype=torch.int32)
offs = torch.cumsum(counts, 0).to(torch.int32)

for name, K, N in SHAPES:
    a = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    w_te = torch.randn(G, N, K, device=dev, dtype=torch.bfloat16)   # TE layout [G, out, in]
    w_kn = w_te.transpose(1, 2)                                     # [G, K, N] view

    def fwd():
        return torch._grouped_mm(a, w_kn, offs=offs)

    def fwd_bwd_grouped():
        x = a.clone().requires_grad_(True)
        w = w_kn.clone().requires_grad_(True)
        out = torch._grouped_mm(x, w, offs=offs)
        out.float().sum().backward()

    def fwd_bwd_loop():
        x = a.clone().requires_grad_(True)
        w = w_te.clone().requires_grad_(True)
        outs = []
        start = 0
        for e in range(G):
            n = T // G
            outs.append(x[start:start + n] @ w[e].t())
            start += n
        torch.cat(outs, 0).float().sum().backward()

    dt_f = bench(fwd)
    dt_fb = bench(fwd_bwd_grouped)
    dt_loop = bench(fwd_bwd_loop, n=5)
    flops = 2 * T * K * N
    print(f"{name} (K={K}, N={N}): fwd {dt_f * 1e3:6.2f} ms | fwd+bwd {dt_fb * 1e3:6.2f} ms "
          f"({3 * flops / dt_fb / 1e12:.0f} TFLOP/s) | mublas-loop fwd+bwd {dt_loop * 1e3:6.2f} ms")
