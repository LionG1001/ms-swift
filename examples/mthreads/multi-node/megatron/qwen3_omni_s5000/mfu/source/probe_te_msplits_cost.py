"""Does TE's GroupedLinear pay a per-call cost when m_splits changes?

In the padded-MoE path m_splits is the capacity list, which is rebuilt once per step per layer, so
within a step it is constant; but the stock path passes the exact counts, which change every call.
The 2-node runs show the per-layer host sync is gone (the sync timer no longer prints) yet the
step is 4-6 s slower than baseline, so something else got more expensive. This probe times TE's
GroupedLinear with (a) a fixed m_splits, (b) a fresh but equal list each call, and (c) the stock
dispatcher's exact counts, to see whether list identity or list values drive the cost.
"""
import time

import torch
import transformer_engine.pytorch as te

dev = "musa"
G, K, N = 32, 2048, 1536
rows = 65536
torch.manual_seed(0)

fc = te.GroupedLinear(G, K, N, params_dtype=torch.bfloat16, bias=False).to(dev)
x = torch.randn(rows, K, device=dev, dtype=torch.bfloat16) * 0.1
base = [rows // G] * G


def bench(label, fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / n
    # host-side (launch) time: no synchronize, so it shows Python/TE overhead per call
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    host = (time.perf_counter() - t0) / n
    torch.musa.synchronize()
    print(f"{label}: total {dt * 1e3:6.2f} ms | host {host * 1e3:6.2f} ms/call")


bench("fixed list object       ", lambda: fc(x, base))
bench("fresh equal list        ", lambda: fc(x, list(base)))
bench("fresh list, jittered    ", lambda: fc(x, [v + (i % 3) * 8 for i, v in enumerate(base)]))
bench("fresh list, one changed ", lambda: fc(x, [v + (8 if i == 0 else 0) for i, v in enumerate(base)]))

# Does the padded size matter? Same m_splits but more rows (the padded layout runs +8..10% rows).
x_big = torch.randn(int(rows * 1.08), K, device=dev, dtype=torch.bfloat16) * 0.1
big = [x_big.shape[0] // G] * G
bench("8% more rows            ", lambda: fc(x_big, big))
