"""Can TE's fused permute run with num_out_tokens=-1 and give a usable size without a host sync?

num_out_tokens=-1 means "size the output from the routing map itself". If the output's shape[0] is
available on the host right away (i.e. the kernel is not the thing that forces the D2H), the
stock dispatcher's counts.cpu() is avoidable with the stock kernel: permute first, take the padded
row count from the output shape, and only the per-expert m_splits would still need the counts.
This probe measures: correctness vs the exact-count call, and the host cost of the call.
"""
import time

import torch
from transformer_engine.pytorch.permutation import moe_permute_with_probs, moe_unpermute

dev = "musa"
T, E, H, topk = 32768, 32, 2048, 8
torch.manual_seed(0)
logits = torch.randn(T, E, device=dev) + torch.linspace(1.5, -1.5, E, device=dev)
routing = torch.zeros(T, E, device=dev, dtype=torch.int32)
idx = torch.topk(logits, 2, dim=-1).indices
routing.scatter_(1, idx, 1)
probs = (torch.softmax(logits, -1) * routing).to(torch.bfloat16)
hidden = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.1

counts = routing.sum(0, dtype=torch.int32)
total = int(counts.sum().item())
print(f"real pairs = {total} (T*topk upper = {T * topk})")

res_a = moe_permute_with_probs(hidden, probs, routing, num_out_tokens=total)
res_b = moe_permute_with_probs(hidden, probs, routing, num_out_tokens=-1)
print("return arity:", len(res_a), len(res_b))
a, map_a = res_a[0], res_a[1]
b, map_b = res_b[0], res_b[1]
torch.musa.synchronize()
print(f"exact: out {tuple(a.shape)} map {tuple(map_a.shape)} | auto: out {tuple(b.shape)} map {tuple(map_b.shape)}")
print(f"outputs equal: {torch.equal(a, b)}  maps equal: {torch.equal(map_a, map_b)}")

# unpermute with merging probs reproduces the combine (this is what the stock dispatcher does)
back = moe_unpermute(b, map_b, merging_probs=None, restore_shape=(T, H), map_type="mask", probs=probs)
torch.musa.synchronize()
print(f"unpermute(auto) -> {tuple(back.shape)} finite={bool(torch.isfinite(back).all())}")


def host_time(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    host = (time.perf_counter() - t0) / n
    torch.musa.synchronize()
    total_t = (time.perf_counter() - t0) / n
    return host, total_t


h1, t1 = host_time(lambda: moe_permute_with_probs(hidden, probs, routing, num_out_tokens=total))
h2, t2 = host_time(lambda: moe_permute_with_probs(hidden, probs, routing, num_out_tokens=-1))
h3, t3 = host_time(lambda: (int(routing.sum(0, dtype=torch.int32).sum().item())))
print(f"permute exact : host {h1 * 1e3:.2f} ms  total {t1 * 1e3:.2f} ms")
print(f"permute auto  : host {h2 * 1e3:.2f} ms  total {t2 * 1e3:.2f} ms")
print(f"counts to host: host {h3 * 1e3:.2f} ms  total {t3 * 1e3:.2f} ms")
