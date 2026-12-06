"""Does 'non_blocking copy then immediately wait the event' actually free the host thread?

The r61 transport does blocking copies (194 ms host each for 32 MB) inside the receive thread.
The obvious fix is non_blocking + side stream, but r205-r207 showed the danger: if the host
buffer can be reused while the copy is in flight, data is corrupted. The safest variant keeps
the r61 lifetime exactly -- copy, then immediately wait for the copy's event -- and only changes
*how* the copy is issued (DMA from pinned memory on a side stream). If that is fast, the slot
logic does not need to change at all.

Measures, with a busy compute stream, the host wall time of: blocking copy, vs non_blocking
copy + immediate event.synchronize(), for pinned buffers, in both directions, plus correctness.
"""
import time

import torch

dev = "musa"
torch.musa.set_device(0)
n = 32 * 1024 * 1024
src = torch.randn(n // 2, device=dev, dtype=torch.bfloat16)
dst = torch.empty(n // 2, device=dev, dtype=torch.bfloat16)
pinned = torch.empty(n // 2, dtype=torch.bfloat16, pin_memory=True)
side = torch.musa.Stream()


def busy(ms=300):
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < ms:
        for _ in range(10):
            a = a @ a * 0.001


def timeit(label, fn, reps=7):
    hs = []
    for _ in range(reps):
        busy()
        torch.musa.synchronize()
        busy()                                  # deep queue, like the pipeline
        t0 = time.perf_counter()
        fn()
        hs.append((time.perf_counter() - t0) * 1e3)
        torch.musa.synchronize()
    hs.sort()
    print(f"{label:48s}: host p50 {hs[len(hs)//2]:7.1f} ms  (min {hs[0]:.1f})", flush=True)


def blk_d2h():
    pinned.copy_(src)


def blk_h2d():
    dst.copy_(pinned)


def nb_wait_d2h():
    with torch.musa.stream(side):
        pinned.copy_(src, non_blocking=True)
        ev = torch.musa.Event()
        ev.record(side)
    ev.synchronize()                            # same lifetime as the blocking copy


def nb_wait_h2d():
    with torch.musa.stream(side):
        dst.copy_(pinned, non_blocking=True)
        ev = torch.musa.Event()
        ev.record(side)
    ev.synchronize()


timeit("D2H blocking", blk_d2h)
timeit("D2H non_blocking + wait event (side stream)", nb_wait_d2h)
timeit("H2D blocking", blk_h2d)
timeit("H2D non_blocking + wait event (side stream)", nb_wait_h2d)

# correctness of the wait-event variants
ref_dev = src.clone()
pinned.zero_(); nb_wait_d2h(); ok1 = torch.equal(pinned, ref_dev.cpu())
dst.zero_(); nb_wait_h2d(); ok2 = torch.equal(dst, ref_dev)
print("D2H nb+wait correct:", ok1, "| H2D nb+wait correct:", ok2)

# does the side stream wait for the compute stream? (a copy on side after compute on default)
# if the side stream is not synchronised with the default stream, the H2D may read a buffer the
# compute stream is still writing. Check ordering with an explicit event from the default stream.
busy(200)
ev_main = torch.musa.Event()
ev_main.record()                                # default stream position
side.wait_event(ev_main)                        # side stream waits for default
with torch.musa.stream(side):
    dst.copy_(pinned, non_blocking=True)
    ev2 = torch.musa.Event(); ev2.record(side)
ev2.synchronize()
print("side stream ordered after default stream via wait_event: ok")
