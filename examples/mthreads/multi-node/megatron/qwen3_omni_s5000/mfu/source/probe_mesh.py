#!/usr/bin/env python3
"""Standalone check of the pipeline TCP mesh (qwen_tcp_p2p.setup_tcp_mesh) outside training.

torchrun --nnodes 2 --node_rank R --nproc_per_node 8 probe_mesh.py
Prints the advertised address of every rank, builds the mesh, exchanges one
32 MiB message per direction, and reports round-trip times; repeats the whole
build REPEATS times by resetting the module state.
"""

import os
import sys
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

sys.path.insert(0, "/repro/source")
import qwen_tcp_p2p as t  # noqa: E402

rank = int(os.environ["RANK"])
torch.musa.set_device(int(os.environ.get("LOCAL_RANK", 0)))
dist.init_process_group(backend="gloo", timeout=timedelta(seconds=120))
repeats = int(os.environ.get("REPEATS", "3"))
for it in range(repeats):
    t._peers = {}
    t0 = time.perf_counter()
    peers = t.setup_tcp_mesh()
    build = time.perf_counter() - t0
    peer = next(iter(peers))
    buf = torch.randn(8192, 2048, dtype=torch.bfloat16, device="musa")
    dist.barrier()
    t0 = time.perf_counter()
    if rank < peer:
        t.tcp_isend(buf, peer).wait()
        t.tcp_irecv(buf, peer).wait()
    else:
        t.tcp_irecv(buf, peer).wait()
        t.tcp_isend(buf, peer).wait()
    rtt = (time.perf_counter() - t0) * 1e3
    if rank % 8 == 0 or rank % 8 == 7:
        print(f"MESH rank {rank} peer {peer} build {build:.2f}s rtt {rtt:.1f}ms", flush=True)
    for p in peers.values():
        for s in (p.send_sock, p.recv_sock, p.ctrl_send_sock, p.ctrl_recv_sock):
            s.close()
print("PROBE_OK" if rank == 0 else "", flush=True)
dist.barrier()
