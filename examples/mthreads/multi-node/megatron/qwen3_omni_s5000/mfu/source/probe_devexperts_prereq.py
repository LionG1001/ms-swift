"""Implementation prerequisites for the device-offset MoE path.

1. Does torch._grouped_mm have an autograd kernel (a.out grads for `a` and `b`)?
2. Which forward does TEGroupedMLP take in our config: TE OperationFuser or the per-expert
   grouped-linear path? (print the flags and, if already imported, the code path)
"""
import torch

dev = "musa"
G, K, N = 32, 2048, 1536
a = torch.randn(4096, K, device=dev, dtype=torch.bfloat16).requires_grad_(True)
w = torch.randn(G, K, N, device=dev, dtype=torch.bfloat16).requires_grad_(True)
counts = torch.full((G,), 4096 // G, device=dev, dtype=torch.int32)
offs = torch.cumsum(counts, 0).to(torch.int32)

try:
    out = torch._grouped_mm(a, w, offs=offs)
    print("forward OK", tuple(out.shape), "requires_grad:", out.requires_grad)
    try:
        (out.float().sum()).backward()
        print("backward OK: a.grad", None if a.grad is None else tuple(a.grad.shape),
              "| w.grad", None if w.grad is None else tuple(w.grad.shape))
    except Exception as exc:  # noqa: BLE001
        print("backward FAILED:", type(exc).__name__, str(exc)[:200])
except Exception as exc:  # noqa: BLE001
    print("forward FAILED:", type(exc).__name__, str(exc)[:200])

# does the config enable the TE op fuser? (affects which forward path TEGroupedMLP takes)
try:
    import inspect

    from megatron.core.transformer.moe import experts

    src = inspect.getsource(experts.TEGroupedMLP.forward)
    print("\nforward() source (first 40 lines):")
    print("\n".join(src.splitlines()[:40]))
except Exception as exc:  # noqa: BLE001
    print("\nTEGroupedMLP.forward introspection FAILED:", type(exc).__name__, str(exc)[:200])
