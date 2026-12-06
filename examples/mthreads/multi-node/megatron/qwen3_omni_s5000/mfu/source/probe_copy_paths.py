"""Host<->device copy paths on this MUSA build: what does a 32 MB staging copy really cost?

The 2-node trace shows 61 memcpyAsync calls of ~100 ms each inside the TCP receive thread: that is
the pageable H2D landing (dev[:n].copy_(host_u8)) and the send-side D2H staging. Those copies
block the receive thread, so the main thread's wait_recv starves the GPU (13 s/step idle).

This measures, on one GPU with a compute stream busy in the background (like the pipeline):
  pageable  D2H / HtoD via tensor.copy_
  pinned    D2H / HtoD via tensor.copy_
  async     copy_ on a side stream + event (does the host thread return right away?)
and reports host wall time per copy and whether the copy overlaps with compute.
"""
import os
import time

import torch

dev = "musa"
torch.musa.set_device(0)
MB = 1024 * 1024
n = 32 * MB
src_dev = torch.randn(n // 2, device=dev, dtype=torch.bfloat16)
dst_dev = torch.empty(n // 2, device=dev, dtype=torch.bfloat16)
pageable = torch.empty(n // 2, dtype=torch.bfloat16)
pinned = torch.empty(n // 2, dtype=torch.bfloat16, pin_memory=True)


def busy(ms=400):
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < ms:
        for _ in range(10):
            a = a @ a * 0.001
    return a


def timeit(label, fn, reps=5):
    host = []
    for _ in range(reps):
        busy(300)                          # GPU queue deep, like the pipeline
        torch.musa.synchronize()
        busy(300)
        t0 = time.perf_counter()
        fn()
        host.append((time.perf_counter() - t0) * 1e3)
        torch.musa.synchronize()
    host.sort()
    print(f"{label:34s}: host {host[len(host)//2]:8.1f} ms (min {host[0]:.1f}, max {host[-1]:.1f})", flush=True)


timeit("D2H pageable  tensor.copy_", lambda: pageable.copy_(src_dev))
timeit("D2H pinned    tensor.copy_", lambda: pinned.copy_(src_dev))
timeit("H2D pageable  tensor.copy_", lambda: dst_dev.copy_(pageable))
timeit("H2D pinned    tensor.copy_", lambda: dst_dev.copy_(pinned))

side = torch.musa.Stream()
ev = torch.musa.Event()


def async_d2h():
    with torch.musa.stream(side):
        pageable.copy_(src_dev, non_blocking=True)
        ev.record(side)


def async_h2d():
    with torch.musa.stream(side):
        dst_dev.copy_(pageable, non_blocking=True)
        ev.record(side)


timeit("D2H pageable  non_blocking side stream", async_d2h)
timeit("H2D pageable  non_blocking side stream", async_h2d)

# does non_blocking actually return before the copy lands? check by polling the event right away
busy(300)
t0 = time.perf_counter()
async_h2d()
t_host = (time.perf_counter() - t0) * 1e3
t0 = time.perf_counter()
ev.synchronize()
t_wait = (time.perf_counter() - t0) * 1e3
print(f"H2D non_blocking: host returned after {t_host:.1f} ms, event waited {t_wait:.1f} ms more")
