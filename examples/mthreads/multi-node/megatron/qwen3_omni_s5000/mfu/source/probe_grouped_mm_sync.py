"""Does torch._grouped_mm synchronize the host on every call?

The device-offset MoE path showed 9.9 ms of host wall time per fc1 launch in the real pipeline
(r128), which looks like an internal D2H sync. In a pipeline the GPU queue is deep, so any host
sync would drain it and defeat the purpose.

Method: fill the queue with independent work, then time a single _grouped_mm call without any
synchronize(). If the call blocks on the queue, its wall time scales with the queued work and is
much larger than its steady-state GPU time.
"""
import time

import torch

dev = "musa"
G, K, N, T = 32, 2048, 1536, 65536
a = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
b = torch.randn(G, K, N, device=dev, dtype=torch.bfloat16)
counts = torch.full((G,), T // G, device=dev, dtype=torch.int32)
offs = torch.cumsum(counts, 0).to(torch.int32)


def fill_queue(ms_target):
    """Enqueue ~ms_target of independent GPU work (matmuls are big and simple)."""
    x = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    y = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    n = 0
    while (time.perf_counter() - t0) * 1e3 < ms_target:
        for _ in range(50):
            x = x @ y
        torch.musa.synchronize() if False else None
        n += 50
        break
    return n


def measure(label, prefill_ms):
    for _ in range(3):
        torch._grouped_mm(a, b, offs=offs)
    torch.musa.synchronize()
    if prefill_ms:
        x = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        y = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        t = time.perf_counter()
        reps = 0
        while (time.perf_counter() - t) * 1e3 < prefill_ms and reps < 200:
            x = x @ y
            reps += 1
        prefill_latency = (time.perf_counter() - t) * 1e3
    else:
        prefill_latency, reps = 0.0, 0
    t0 = time.perf_counter()
    torch._grouped_mm(a, b, offs=offs)
    host_ms = (time.perf_counter() - t0) * 1e3
    torch.musa.synchronize()
    total_ms = (time.perf_counter() - t0) * 1e3
    print(f"{label}: host time {host_ms:6.2f} ms | incl. wait {total_ms:6.2f} ms "
          f"(prefill {prefill_latency:6.1f} ms, {reps} matmuls queued)")


measure("empty queue      ", 0)
measure("queue ~ 20 ms    ", 20)
measure("queue ~ 100 ms   ", 100)
