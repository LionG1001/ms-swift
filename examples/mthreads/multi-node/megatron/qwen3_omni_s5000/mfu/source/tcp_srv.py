#!/usr/bin/env python3
"""Tiny TCP sink for node-to-node throughput checks.
python3 tcp_srv.py <bind_ip> <port>   (prints MiB/s per connection)"""
import socket
import sys
import time

bind, port = sys.argv[1], int(sys.argv[2])
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((bind, port))
s.listen(8)
print(f"listening {bind}:{port}", flush=True)
while True:
    c, a = s.accept()
    n, t = 0, None
    while True:
        b = c.recv(1 << 20)
        if not b:
            break
        if t is None:
            t = time.perf_counter()
        n += len(b)
    dt = time.perf_counter() - t
    print(f"{bind} got {n / 2**20:.0f} MiB in {dt:.3f}s = {n / 2**20 / dt:.0f} MiB/s from {a[0]}", flush=True)
