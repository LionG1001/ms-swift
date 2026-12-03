#!/usr/bin/env python3
"""Pinned vs pageable staging costs for a 32 MiB pipeline tensor.

server (host B): python3 probe_pinned_tcp.py server [port]
client (host A): python3 probe_pinned_tcp.py client <server_ip> [port]
On the client: D2H copy into pageable vs pinned, H2D copy from each, userspace
memcpy read of each, TCP sendall of each to the server, TCP recv_into each (server
echoes back), all as best-of-3 wall time.
"""
import socket
import sys
import time

import torch
import torch_musa  # noqa: F401

MiB = 32
N = MiB << 20


def timed(label, fn, n=3):
    best = 1e9
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    print(f"{label:<46} {best * 1e3:8.1f} ms", flush=True)
    return best


def server(port):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(8)
    while True:
        c, _ = s.accept()
        c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        buf = bytearray(1 << 20)
        total = 0
        while True:
            b = c.recv(1 << 20)
            if not b:
                break
            total += len(b)
            c.sendall(b)  # echo stream back
        c.close()
        print("server echoed", total >> 20, "MiB", flush=True)


def recv_n(c, view, n):
    got = 0
    while got < n:
        k = c.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("closed")
        got += k


def client(ip, port):
    dev = torch.randn(N // 2, dtype=torch.bfloat16, device="musa")
    page = torch.empty(N // 2, dtype=torch.bfloat16)
    pinned = torch.empty(N // 2, dtype=torch.bfloat16, pin_memory=True)
    dst = torch.empty(N // 2, dtype=torch.bfloat16, device="musa")
    torch.musa.synchronize()
    print(f"[{socket.gethostname()}] torch {torch.__version__}, pinned.is_pinned={pinned.is_pinned()}")
    timed("D2H 32MiB -> pageable", lambda: (page.copy_(dev), torch.musa.synchronize()))
    timed("D2H 32MiB -> pinned", lambda: (pinned.copy_(dev), torch.musa.synchronize()))
    timed("H2D 32MiB <- pageable", lambda: (dst.copy_(page), torch.musa.synchronize()))
    timed("H2D 32MiB <- pinned", lambda: (dst.copy_(pinned), torch.musa.synchronize()))
    mv_p = memoryview(page.numpy()).cast("B")
    mv_q = memoryview(pinned.numpy()).cast("B")
    tmp = bytearray(N)

    def cp(mv):
        tmp[:N] = mv[:N]

    timed("userspace memcpy read pageable (32MiB)", lambda: cp(mv_p))
    timed("userspace memcpy read pinned (32MiB)", lambda: cp(mv_q))
    for name, mv in (("pageable", mv_p), ("pinned", mv_q)):
        s = socket.create_connection((ip, port))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        timed(f"sendall 32MiB from {name} -> peer", lambda s=s, mv=mv: s.sendall(mv[:N]), n=2)
        s.close()
    for name, buf in (("pageable", page), ("pinned", pinned)):
        s = socket.create_connection((ip, port))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        view = memoryview(buf.numpy()).cast("B")

        def echo(s=s, view=view):
            s.sendall(mv_p[:N])
            recv_n(s, view, N)

        timed(f"send 32MiB + recv_into {name} <- peer (echo)", echo, n=2)
        s.close()


if __name__ == "__main__":
    if sys.argv[1] == "server":
        server(int(sys.argv[2]) if len(sys.argv) > 2 else 30120)
    else:
        client(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 30120)
