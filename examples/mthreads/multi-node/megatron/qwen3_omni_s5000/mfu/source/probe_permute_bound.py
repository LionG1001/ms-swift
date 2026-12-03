"""Does TE's fused MoE permute tolerate num_out_tokens larger than the actual count?

If yes, the per-layer host sync can be removed entirely: pass a static upper bound as the
output size, compute per-expert counts on the device, and feed torch._grouped_mm a device-side
cumulative offset (see docs/设备端m_splits_需求规格.md).

Run in the training image with one GPU.
"""
import torch

dev = "musa"
T, E, H, topk = 8192, 32, 2048, 8

torch.manual_seed(0)
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
routing = torch.zeros(T, E, device=dev, dtype=torch.bool)
probs = torch.rand(T, E, device=dev, dtype=torch.bfloat16)
idx = torch.topk(probs, topk, dim=-1).indices
routing.scatter_(1, idx, True)
probs = probs * routing

counts_dev = routing.sum(0, dtype=torch.int32)          # device-side, no sync
total = int(counts_dev.sum().item())                     # host value for the reference call only
upper = T * topk                                         # static upper bound
print(f"actual pairs {total}, upper bound {upper} ({upper / max(total, 1):.1f}x)")

import transformer_engine.pytorch as te  # noqa: E402

perm = te.permutation.moe_permute_with_probs if hasattr(te, "permutation") else None
if perm is None:
    from transformer_engine.pytorch.permutation import moe_permute_with_probs as perm

# exact-count reference
try:
    out_ref, map_ref = perm(hidden, probs, routing, num_out_tokens=total, fused=True)[:2]
    print("exact-count permute OK:", tuple(out_ref.shape))
except Exception as exc:  # noqa: BLE001
    print("exact-count permute FAILED:", type(exc).__name__, str(exc)[:200])
    raise SystemExit(0)

# upper-bound allocation
try:
    out_up, map_up = perm(hidden, probs, routing, num_out_tokens=upper, fused=True)[:2]
    torch.musa.synchronize()
    print("upper-bound permute OK:", tuple(out_up.shape))
    same_map = torch.equal(map_ref, map_up)
    same_rows = torch.equal(out_ref, out_up[:total])
    print(f"mapping identical: {same_map}; first {total} rows identical: {same_rows}")
    if not same_rows:
        d = (out_ref.float() - out_up[:total].float()).abs().max().item()
        print("  max|diff| on the valid rows:", d)
except Exception as exc:  # noqa: BLE001
    print("upper-bound permute FAILED:", type(exc).__name__, str(exc)[:300])
