#!/usr/bin/env python3
"""Send 64 MiB over TCP to each host:port given; prints MiB/s.
python3 tcp_cli.py host[:port] ..."""
import socket
import sys
import time

for spec in sys.argv[1:]:
    host, _, port = spec.partition(":")
    port = int(port or 29800)
    try:
        s = socket.create_connection((host, port), timeout=20)
        buf = bytes(1 << 20) * 64
        t = time.perf_counter()
        s.sendall(buf)
        s.close()
        dt = time.perf_counter() - t
        print(f"{host}: sent 64 MiB in {dt:.3f}s = {64 / dt:.0f} MiB/s", flush=True)
    except Exception as exc:
        print(f"{host}: {type(exc).__name__} {exc}", flush=True)
