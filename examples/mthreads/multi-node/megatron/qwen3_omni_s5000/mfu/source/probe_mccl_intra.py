"""Node-internal MCCL AllGather / ReduceScatter bandwidth on this host (8 GPUs, one node).

The 2-node trace shows the MoE dispatch collectives (8 MB bf16 AllGather over the 4-rank
node-internal EP group) at p50 1.17 ms, with the fastest calls at 105 us. The per-rank pair counts
are within 1.16x of each other, so this is not expert load imbalance. Either the transport is slow
(8 GB/s) or the ranks arrive at different times. This probe isolates the transport: all ranks
synchronize before each call, so the measured time is the collective itself.

Sizes are the ones the trace reports: AllGather in 2 MB / out 8 MB per rank; ReduceScatter 8 MB in.
Run with torchrun --nproc_per_node=4 (the EP group size) and 8 for comparison.
"""
import os
import time

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("mccl")
torch.musa.set_device(rank)
dev = torch.device("musa", rank)
group = dist.new_group(list(range(world)), backend="mccl")

EP = 4
if rank < EP:
    g4 = dist.new_group(list(range(EP)), backend="mccl")
else:
    g4 = dist.new_group(list(range(EP, 2 * EP)), backend="mccl") if world >= 2 * EP else None


def bench(name, fn, nbytes, n=50):
    for _ in range(10):
        fn()
    torch.musa.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / n
    if rank == 0:
        print(f"{name:34s}: {dt * 1e6:8.0f} us  {nbytes / dt / 1e9:7.1f} GB/s (bus)", flush=True)


# AllGather 2 MB per rank -> 8 MB (trace: In 1048576 bf16 elems, Out 4194304)
x = torch.randn(1024 * 1024, device=dev, dtype=torch.bfloat16)          # 2 MB
out = torch.empty(4 * x.numel(), device=dev, dtype=torch.bfloat16)
bench("EP4 all_gather 2MB->8MB (size)",
      lambda: dist.all_gather_into_tensor(out, x, group=g4), 8e6)
bench("EP4 all_gather 2MB->8MB (time only)",
      lambda: dist.all_gather_into_tensor(out, x, group=g4), 0)

big = torch.randn(16 * 1024 * 1024, device=dev, dtype=torch.bfloat16)   # 32 MB
out_big = torch.empty(4 * big.numel(), device=dev, dtype=torch.bfloat16)
bench("EP4 all_gather 32MB->128MB", lambda: dist.all_gather_into_tensor(out_big, big, group=g4), 128e6)

rs_in = torch.randn(4 * x.numel(), device=dev, dtype=torch.bfloat16)    # 8 MB in
rs_out = torch.empty(x.numel(), device=dev, dtype=torch.bfloat16)
bench("EP4 reduce_scatter 8MB->2MB", lambda: dist.reduce_scatter_tensor(rs_out, rs_in, group=g4), 8e6)

# large message bandwidth for reference (what the interconnect can really do)
huge = torch.randn(256 * 1024 * 1024 // 2, device=dev, dtype=torch.bfloat16)   # 256 MB
huge_out = torch.empty(huge.numel(), device=dev, dtype=torch.bfloat16)
bench("EP4 all_reduce 256MB", lambda: dist.all_reduce(huge, group=g4), 2 * 256e6)

# point-to-point latency / bandwidth between rank 0 and 1 (what the pipeline transport sees)
if world >= 2:
    peer = 1 if rank == 0 else 0
    buf = torch.randn(32 * 1024 * 1024 // 2, device=dev, dtype=torch.bfloat16)   # 32 MB
    if rank < 2:
        def p2p():
            if rank == 0:
                dist.send(buf, peer, group=g4)
                dist.recv(buf, peer, group=g4)
            else:
                dist.recv(buf, peer, group=g4)
                dist.send(buf, peer, group=g4)
        bench("P2P ping-pong 32MB (r0<->r1)", p2p, 2 * 32e6)
dist.barrier()
dist.destroy_process_group()
