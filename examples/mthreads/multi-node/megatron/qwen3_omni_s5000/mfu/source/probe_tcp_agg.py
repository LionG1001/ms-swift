#!/usr/bin/env python3
"""Aggregate TCP throughput between the two hosts with N parallel streams of SIZE MiB.

server (on 10.121.32.17):  python3 probe_tcp_agg.py server N
client (on 10.121.32.16):  python3 probe_tcp_agg.py client <dst_ip> N [SIZE_MiB] [REPEAT]
Prints per-round wall time for all N streams to deliver SIZE MiB each and the aggregate GB/s.
"""
import socket
import sys
import threading
import time

PORT0 = 30110


def server(n):
    socks = []
    for i in range(n):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", PORT0 + i))
        s.listen(1)
        socks.append(s)

    def serve(s, i):
        while True:
            c, _ = s.accept()
            c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
            got = 0
            while True:
                b = c.recv(1 << 20)
                if not b:
                    break
                got += len(b)
            c.close()
            print(f"stream {i} got {got >> 20} MiB", flush=True)

    for i, s in enumerate(socks):
        threading.Thread(target=serve, args=(s, i), daemon=True).start()
    print("server ready", flush=True)
    while True:
        time.sleep(3600)


def client(dst, n, size_mib=32, repeat=3):
    payload = bytearray(1 << 20)
    for rnd in range(repeat):
        conns = []
        for i in range(n):
            c = socket.create_connection((dst, PORT0 + i))
            c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
            conns.append(c)
        barrier = threading.Barrier(n + 1)
        done = [0.0] * n

        def run(i):
            barrier.wait()
            for _ in range(size_mib):
                conns[i].sendall(payload)
            done[i] = time.perf_counter()

        threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        barrier.wait()
        t0 = time.perf_counter()
        for t in threads:
            t.join()
        wall = max(done) - t0
        total = n * size_mib / 1024
        print(f"round {rnd}: {n} x {size_mib} MiB to {dst}: wall {wall * 1e3:.0f} ms, aggregate {total / wall:.2f} GB/s, "
              f"per-stream {size_mib / 1024 / ((max(done) - min(done)) or 1e-9) if n > 1 else 0:.0f}", flush=True)
        for c in conns:
            c.close()
        time.sleep(1)


if __name__ == "__main__":
    if sys.argv[1] == "server":
        server(int(sys.argv[2]))
    else:
        client(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 32, int(sys.argv[5]) if len(sys.argv) > 5 else 3)
