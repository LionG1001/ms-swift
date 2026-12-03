#!/usr/bin/env python3
"""Is copying into/out of an MCCL symmetric window slow? (torchrun --nproc_per_node=2)

qwen_ace_sync stages every bucket through windows allocated by mcclMemAlloc. The
aceparamgrad2 trace attributes ~0.47 s of MemTransfer(d2d) to ~184 such copies of
160 MB, i.e. ~55 GB/s, while plain torch-to-torch copies run at ~660 GB/s. This
probe times torch -> window, window -> torch and torch -> torch for 160 MB, and
counts how many MemTransfer events each mechanism emits under the profiler.
"""

import ctypes
import json
import os
import statistics
import time
from datetime import timedelta

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist
import megatron.core.distributed.distributed_data_parallel  # noqa: F401  (torch.cuda -> MUSA swap)
from ace_alltoall import _alloc_window, _libs, ace_comm

N = 80_000_000
REPEAT = 20


def timed(fn):
    torch.musa.synchronize()
    start = time.perf_counter()
    for _ in range(REPEAT):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - start) / REPEAT


def main():
    rank = int(os.environ["RANK"])
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", timeout=timedelta(seconds=120))
    group = dist.new_group([0, 1])
    lib, musa = _libs()
    comm = ace_comm(group).comm
    nbytes = N * 2
    win = _alloc_window(lib, comm, 2 * nbytes)
    src = torch.randn(N, dtype=torch.bfloat16, device="musa")
    dst = torch.empty_like(src)
    stream_ptr = ctypes.c_void_p(torch.musa.current_stream().musa_stream)

    def memcpy(dst_ptr, src_ptr):
        rc = musa.musaMemcpyAsync(dst_ptr, src_ptr, nbytes, 3, stream_ptr)
        assert rc == 0, rc

    cases = {
        "torch_to_torch": lambda: memcpy(ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(src.data_ptr())),
        "torch_to_window": lambda: memcpy(win, ctypes.c_void_p(src.data_ptr())),
        "window_to_torch": lambda: memcpy(ctypes.c_void_p(dst.data_ptr()), win),
        "window_to_window": lambda: memcpy(ctypes.c_void_p(win.value + nbytes), win),
    }
    for fn in cases.values():
        for _ in range(3):
            fn()
    result = {"rank": rank, "bytes": nbytes}
    for name, fn in cases.items():
        seconds = timed(fn)
        result[name] = {"ms": round(seconds * 1e3, 3), "GBps": round(nbytes / seconds / 1e9, 1)}
    # data integrity through the window
    memcpy(win, ctypes.c_void_p(src.data_ptr()))
    memcpy(ctypes.c_void_p(dst.data_ptr()), win)
    torch.musa.synchronize()
    result["roundtrip_ok"] = torch.equal(dst, src)
    if rank == 0:
        from torch.profiler import ProfilerActivity, profile
        activities = [ProfilerActivity.CPU, getattr(ProfilerActivity, "MUSA", ProfilerActivity.CUDA)]
        with profile(activities=activities) as prof:
            cases["torch_to_window"]()
            torch.musa.synchronize()
        key = prof.key_averages()
        result["profile_torch_to_window"] = [(e.key[:40], e.count, round(e.device_time_total / 1e3, 3)) for e in key if "cpy" in e.key.lower() or "Memcpy" in e.key or "MemTransfer" in e.key]
    print("PROBE_RESULT " + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
