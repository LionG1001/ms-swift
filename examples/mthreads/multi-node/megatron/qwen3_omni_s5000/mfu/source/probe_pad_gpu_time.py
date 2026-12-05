"""GPU time (not host time) of the dispatch variants at the real shape.

The fused Triton dispatch cut host time (1.0-1.4 ms vs 2.1-2.6 ms) but the 2-node step got slower
(110 s vs 88 s for the torch-op version), so the kernels themselves must be slow on the GPU. This
measures GPU time per variant with events: torch-op chain, fused (rank + table + gather), and the
gather kernel alone, against TE's stock fused permute for reference.
"""
import time

import torch
from transformer_engine.pytorch.permutation import moe_permute_with_probs

import qwen_pad_kernel as K

dev = "musa"
G, H = 32, 2048
T = 32768
torch.manual_seed(0)
logits = torch.randn(T, G, device=dev) + torch.linspace(1.5, -1.5, G, device=dev)
routing = torch.zeros(T, G, device=dev, dtype=torch.int32)
routing.scatter_(1, torch.topk(logits, 2, dim=-1).indices, 1)
probs = (torch.softmax(logits, -1) * routing).to(torch.bfloat16)
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.1
counts = routing.sum(0, dtype=torch.int32).tolist()
caps = [((c + 7) // 8) * 8 + 8 for c in counts]
caps_dev = torch.tensor(caps, device=dev, dtype=torch.int64)
offsets = torch.cumsum(caps_dev, 0) - caps_dev
R = int(sum(caps))
map_i8 = routing.to(torch.int8)
rank_buf = torch.empty(T, G, dtype=torch.int32, device=dev)
token = torch.zeros(R, dtype=torch.int64, device=dev)
prob = torch.zeros(R, dtype=probs.dtype, device=dev)
out = torch.empty(R, H, dtype=torch.bfloat16, device=dev)


def gpu_ms(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) / n


t_rank = gpu_ms(lambda: K._rank_kernel[(G,)](map_i8, rank_buf, T, E=G, BLOCK_T=1024))
t_table = gpu_ms(lambda: K._table_kernel[(T,)](map_i8, rank_buf, probs, token, prob, caps_dev, offsets,
                                               E=G, BLOCK_E=32))
t_gather = gpu_ms(lambda: K._row_copy_kernel[(R, H // 256)](hidden, token, out, H, R, BLOCK_H=256))
t_fused_total = gpu_ms(lambda: K.fused_dispatch_into(map_i8, probs, hidden, caps_dev, offsets, R))
total_pairs = int(sum(counts))
print(f"T={T} G={G} H={H} pairs={total_pairs} padded={R}")
print(f"rank  kernel : {t_rank:6.2f} ms")
print(f"table kernel : {t_table:6.2f} ms")
print(f"gather kernel: {t_gather:6.2f} ms  ({2 * R * H * 2 / t_gather / 1e9:5.0f} GB/s effective)")
print(f"fused total  : {t_fused_total:6.2f} ms  (incl. allocations)")

routing_b = routing.to(torch.bool)
t_te = gpu_ms(lambda: moe_permute_with_probs(hidden, probs, routing_b, num_out_tokens=total_pairs))
print(f"TE fused permute (exact count): {t_te:6.2f} ms")

# a plain index_select gather for the same rows, as the GPU-side lower bound of a gather
t_idx = gpu_ms(lambda: hidden.index_select(0, token))
print(f"index_select gather        : {t_idx:6.2f} ms  ({2 * R * H * 2 / t_idx / 1e9:5.0f} GB/s effective)")

for bh in (128, 256, 512, 1024):
    try:
        t = gpu_ms(lambda: K._row_copy_kernel[(R, (H + bh - 1) // bh)](hidden, token, out, H, R, BLOCK_H=bh))
        print(f"  gather BLOCK_H={bh:4d}: {t:6.2f} ms")
    except Exception as exc:  # noqa: BLE001
        print(f"  gather BLOCK_H={bh:4d}: {type(exc).__name__}")
