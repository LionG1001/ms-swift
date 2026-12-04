"""Does Megatron/TE's fused MoE permute tolerate num_out_tokens ABOVE the actual pair count?

If it writes only the actual pairs (and the extra rows are just unused allocation), then the
per-layer host sync can be removed completely: pass a static upper bound as the output size,
compute per-expert counts on the device, and feed torch._grouped_mm a device-side cumsum offset.

Run inside the training image with one GPU. Uses Megatron's own permute() so the call path is
exactly what the dispatcher uses.
"""
import torch

dev = "musa"
T, E_local, H, topk = 8192, 32, 2048, 8

torch.manual_seed(0)
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
probs = torch.rand(T, E_local, device=dev, dtype=torch.bfloat16)
# ~2 selected experts per token (what the AllGather dispatcher's local_map looks like at EP4)
sel = torch.rand(T, E_local, device=dev) < (2.0 / E_local)
routing = sel
probs = probs * routing.float().to(probs.dtype)

from megatron.core.transformer.moe import moe_utils  # noqa: E402

counts = routing.sum(0, dtype=torch.int32)
total = int(counts.sum().item())
print(f"tokens={T} local_experts={E_local} actual pairs={total} upper(T*topk)={T * topk}")

out_ref, probs_ref, map_ref, _, _ = moe_utils.permute(hidden, routing, probs=probs, num_out_tokens=total, fused=True)
torch.musa.synchronize()
print("exact-count permute OK:", tuple(out_ref.shape), "map", tuple(map_ref.shape))

upper = T * topk
try:
    out_up, probs_up, map_up, _, _ = moe_utils.permute(hidden, routing, probs=probs, num_out_tokens=upper, fused=True)
    torch.musa.synchronize()
    print("upper-bound permute OK:", tuple(out_up.shape), "map", tuple(map_up.shape))
    same_rows = torch.equal(out_ref, out_up[:total])
    same_probs = torch.equal(probs_ref, probs_up[:total])
    same_map = torch.equal(map_ref, map_up)
    print(f"first {total} rows identical: {same_rows} | probs identical: {same_probs} | mapping identical: {same_map}")
    tail = out_up[total:]
    print(f"tail rows: all zero = {bool((tail == 0).all())}, |tail|max = {tail.abs().max().item():.3f}")
    print(f"tail probs: all zero = {bool((probs_up[total:] == 0).all())}")
    # the mapping must point only into [0, total) for the combine to be correct
    print(f"map in [0,total): {bool((map_ref < total).all())} | map max = {int(map_ref.max())}")
except Exception as exc:  # noqa: BLE001
    print("upper-bound permute FAILED:", type(exc).__name__, str(exc)[:300])
