"""Does the event recorded after a non_blocking copy on a side stream REALLY fire when the copy lands?

probe_copy_wait_event.py showed 'non_blocking + wait event' returning in 0.9 ms for a 32 MB copy,
which is faster than any plausible DMA time for 32 MB (~35 GB/s would be needed). Either the copy
is that fast, or the event fires early. If it fires early, the r61 slot logic (which assumes the
copy has landed when the call returns) would read half-written data.

Strict test: after ev.synchronize() returns, overwrite the SOURCE buffer. If the copy were still in
flight, the destination would see the new source bytes. Also time the copy with device events on
the side stream itself (elapsed_time), which measures the actual DMA duration.
"""
import time

import torch

dev = "musa"
torch.musa.set_device(0)
n = 32 * 1024 * 1024
side = torch.musa.Stream()

pinned = torch.zeros(n, dtype=torch.uint8, pin_memory=True)
dst = torch.empty(n, dtype=torch.uint8, device=dev)

# fill source with a known pattern (0x11)
pinned.fill_(0x11)

with torch.musa.stream(side):
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record(side)
    dst.copy_(pinned, non_blocking=True)
    e1.record(side)
t0 = time.perf_counter()
e1.synchronize()
t_host = (time.perf_counter() - t0) * 1e3
print(f"host wait {t_host:.2f} ms | device-side copy duration {e0.elapsed_time(e1):.2f} ms "
      f"({n / e0.elapsed_time(e1) / 1e6:.1f} GB/s)")

# STRICT: overwrite the source right after the wait returns
pinned.fill_(0x22)
torch.musa.synchronize()
bad = int((dst == 0x22).sum().item())
print(f"bytes in dst equal to the NEW source value after overwrite: {bad} / {n}  "
      f"({'EARLY EVENT - unsafe' if bad > 0 else 'event fired after the copy landed - safe'})")

# repeat H2D the other way: device -> pinned, then overwrite device source
src_dev = torch.full((n,), 0x33, dtype=torch.uint8, device=dev)
pinned2 = torch.zeros(n, dtype=torch.uint8, pin_memory=True)
with torch.musa.stream(side):
    a = torch.musa.Event(enable_timing=True); b = torch.musa.Event(enable_timing=True)
    a.record(side)
    pinned2.copy_(src_dev, non_blocking=True)
    b.record(side)
b.synchronize()
src_dev.fill_(0x44)
torch.musa.synchronize()
bad2 = int((pinned2 == 0x44).sum().item())
print(f"D2H: bytes in host buffer equal to the NEW device value: {bad2} / {n}  "
      f"({'EARLY EVENT - unsafe' if bad2 > 0 else 'safe'}) | copy {a.elapsed_time(b):.2f} ms")
