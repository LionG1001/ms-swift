#!/usr/bin/env python3
"""Is the 200 MB/s inter-node send caused by MUSA pinned host memory?

Runs on one node, sends 32 MiB x 10 to a plain TCP sink: (a) from a regular
numpy buffer, (b) from a torch pinned buffer (MUSA host allocator), (c) same
pinned buffer read into numpy first. Usage: python3 probe_pinned_send.py <sink_ip> <port>
"""

import os
import socket
import sys
import time

import numpy as np
import torch
import torch_musa  # noqa: F401

torch.musa.set_device(0)
host, port = sys.argv[1], int(sys.argv[2])
nbytes = 32 << 20
pin = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
pin_u8 = pin.numpy()
page = np.random.default_rng(0).integers(0, 255, nbytes, dtype=np.uint8)
dev = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="musa")


def sink_send(buf, label, rounds=6):
    rates = []
    for _ in range(rounds):
        s = socket.create_connection((host, port), timeout=30)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t = time.perf_counter()
        s.sendall(buf)
        dt = time.perf_counter() - t
        s.close()
        rates.append(32 / dt)
    print(f"PROBE_RESULT {label:<34} median {sorted(rates)[len(rates) // 2]:7.0f} MiB/s  (min {min(rates):.0f}, max {max(rates):.0f})", flush=True)


# CPU read throughput of the pinned buffer (what sendall does internally)
t = time.perf_counter()
_ = bytes(pin_u8[: 32 << 20])
print(f"PROBE_RESULT cpu-read pinned 32MiB: {32 / (time.perf_counter() - t):.0f} MiB/s", flush=True)
t = time.perf_counter()
_ = bytes(page)
print(f"PROBE_RESULT cpu-read pageable 32MiB: {32 / (time.perf_counter() - t):.0f} MiB/s", flush=True)
t = time.perf_counter()
pin.copy_(dev)
torch.musa.synchronize()
print(f"PROBE_RESULT D2H 32MiB into pinned: {(time.perf_counter() - t) * 1e3:.1f} ms", flush=True)
t = time.perf_counter()
pg = dev.cpu()
torch.musa.synchronize()
print(f"PROBE_RESULT D2H 32MiB into pageable: {(time.perf_counter() - t) * 1e3:.1f} ms", flush=True)

sink_send(memoryview(page), "pageable numpy")
sink_send(memoryview(pin_u8), "musa pinned tensor")
pin.copy_(dev)
torch.musa.synchronize()
sink_send(memoryview(pin_u8), "musa pinned after D2H copy")
