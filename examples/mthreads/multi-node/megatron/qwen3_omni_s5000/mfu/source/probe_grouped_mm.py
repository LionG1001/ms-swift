"""Is there a device-offset grouped GEMM in this PyTorch/torch_musa?

Candidates: torch._grouped_mm (cutlass grouped GEMM with device offsets), torch._scaled_grouped_mm,
torch.nested. If torch._grouped_mm works on MUSA we can replace TE's GroupedLinear for the MoE
experts and drop the per-layer host sync (see docs/设备端m_splits_需求规格.md).
"""
import torch

dev = "musa"
print("torch", torch.__version__)
for name in ("_grouped_mm", "_scaled_grouped_mm", "_grouped_mm_out"):
    print(f"hasattr(torch, {name!r}):", hasattr(torch, name))

if not hasattr(torch, "_grouped_mm"):
    raise SystemExit("no torch._grouped_mm")

E, K, N = 8, 128, 256
splits = torch.tensor([3, 5, 2, 8, 1, 4, 6, 7], device=dev, dtype=torch.int32)   # device-side counts
offs = torch.cumsum(splits, 0).to(torch.int32)                                                   # cumulative ends
T = int(splits.sum())
a = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
b = torch.randn(E, K, N, device=dev, dtype=torch.bfloat16)

try:
    out = torch._grouped_mm(a, b, offs=offs.to(torch.int32))
    torch.musa.synchronize()
    print("_grouped_mm OK, out", tuple(out.shape))
except Exception as exc:  # noqa: BLE001
    print("_grouped_mm FAILED:", type(exc).__name__, str(exc)[:300])
    try:
        out = torch._grouped_mm(a, b, offs=offs.to(torch.int32), out_dtype=torch.bfloat16)
        torch.musa.synchronize()
        print("_grouped_mm(out_dtype) OK, out", tuple(out.shape))
    except Exception as exc2:  # noqa: BLE001
        print("_grouped_mm(out_dtype) FAILED:", type(exc2).__name__, str(exc2)[:300])
        raise SystemExit(0)

# numerical check against a per-expert loop
ref = torch.empty_like(out)
start = 0
for e in range(E):
    n = int(splits[e])
    ref[start:start + n] = a[start:start + n] @ b[e]
    start += n
diff = (out.float() - ref.float()).abs().max().item()
print(f"max|diff| vs per-expert loop: {diff:.5f}")

# timing vs TE GroupedLinear with host splits
import time

import transformer_engine.pytorch as te

T2, K2, N2, E2 = 2048 * 8, 2048, 1408, 32
splits2 = torch.full((E2,), T2 // E2, device=dev, dtype=torch.int32)
offs2 = torch.cumsum(splits2, 0).to(torch.int32)
a2 = torch.randn(T2, K2, device=dev, dtype=torch.bfloat16)
b2 = torch.randn(E2, K2, N2, device=dev, dtype=torch.bfloat16)


def bench(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n


try:
    dt = bench(lambda: torch._grouped_mm(a2, b2, offs=offs2.to(torch.int32)))
    print(f"_grouped_mm  T={T2} E={E2} K={K2} N={N2}: {dt * 1e3:.2f} ms")
except Exception as exc:  # noqa: BLE001
    print("_grouped_mm large FAILED:", type(exc).__name__, str(exc)[:200])

gl = te.GroupedLinear(E2, K2, N2, params_dtype=torch.bfloat16).to(dev)
try:
    dt = bench(lambda: gl(a2, [T2 // E2] * E2))
    print(f"TE GroupedLinear same shape (host splits): {dt * 1e3:.2f} ms")
except Exception as exc:  # noqa: BLE001
    print("TE GroupedLinear FAILED:", type(exc).__name__, str(exc)[:200])
