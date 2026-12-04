"""Layout/handling checks for torch._grouped_mm at the real MoE shapes.

Questions:
 1. Does _grouped_mm accept a transposed (non-contiguous) weight view [G, K, N] built from
    TE's stored [G, N, K]?
 2. If not, what does a contiguous copy cost?
 3. Sanity: fc1 (K=2048, N=2*768=1536? in our model moe_intermediate=768, gated -> 1536) and
    fc2 (K=768, N=2048) shapes, timings.
 4. Also check bias support (Megatron's pre-MoE has no bias by default: add_bias_linear=False).
"""
import time

import torch

dev = "musa"


def shape_info(t):
    return f"{tuple(t.shape)} strides={t.stride()} contig={t.is_contiguous()}"


G = 32
# real model: hidden 2048, moe ffn 768, gated -> fc1 out 1536; fc2 out 2048
for name, K, N in (("fc1", 2048, 1536), ("fc2", 768, 2048)):
    a = torch.randn(16384, K, device=dev, dtype=torch.bfloat16)
    w_te = torch.randn(G, N, K, device=dev, dtype=torch.bfloat16)      # TE layout [G, out, in]
    w_kn = w_te.transpose(1, 2)                                        # [G, K, N], non-contiguous
    counts = torch.full((G,), 16384 // G, device=dev, dtype=torch.int32)
    offs = torch.cumsum(counts, 0).to(torch.int32)

    print(f"\n=== {name}: a{shape_info(a)}  w_te{shape_info(w_te)}  view{shape_info(w_kn)}")

    # 1) non-contiguous view
    try:
        out = torch._grouped_mm(a, w_kn, offs=offs)
        torch.musa.synchronize()
        ref = torch.cat([a[i * 512:(i + 1) * 512] @ w_te[i].t() for i in range(G)], 0)
        d = (out.float() - ref.float()).abs().max().item()
        print(f"  view: OK out={tuple(out.shape)} max|diff|={d:.4f}")
    except Exception as exc:  # noqa: BLE001
        print(f"  view: FAILED {type(exc).__name__}: {str(exc)[:180]}")

    # 2) contiguous copy cost
    def bench(fn, n=10, warm=3):
        for _ in range(warm):
            fn()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.musa.synchronize()
        return (time.perf_counter() - t0) / n

    w_contig = w_kn.contiguous()
    dt_copy = bench(lambda: w_te.transpose(1, 2).contiguous())
    dt_mm = bench(lambda: torch._grouped_mm(a, w_contig, offs=offs))
    dt_mm_te = bench(lambda: [a[i * 512:(i + 1) * 512] @ w_te[i].t() for i in range(G)], n=3)
    print(f"  contiguous copy of the weight: {dt_copy * 1e3:.2f} ms   "
          f"_grouped_mm(contig): {dt_mm * 1e3:.2f} ms   per-expert loop: {dt_mm_te * 1e3:.2f} ms")

    # 3) bias support
    b = torch.randn(G, N, device=dev, dtype=torch.bfloat16)
    try:
        out = torch._grouped_mm(a, w_contig, offs=offs, bias=b)
        torch.musa.synchronize()
        print(f"  bias=... : OK, out={tuple(out.shape)}")
    except Exception as exc:  # noqa: BLE001
        print(f"  bias=... : not supported ({type(exc).__name__}: {str(exc)[:120]})")
