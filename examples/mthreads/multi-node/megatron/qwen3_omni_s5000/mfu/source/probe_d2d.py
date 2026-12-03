#!/usr/bin/env python3
"""How fast is a 160 MB device-to-device staging copy on S5000, by mechanism?

The aceparamgrad2 trace shows MemTransfer(d2d) at ~55 GB/s (0.41 s over ~22 GB of
window/staging copies per step). This probe times, for a 160 MB bf16 buffer:
  musaMemcpyAsync(kind=3) on the current stream   (what qwen_ace_sync uses)
  musaMemcpyAsync(kind=3) on a side stream
  tensor.copy_(src)                                (SM copy kernel)
  tensor.clone()
and a 80M-element bf16 add_ (the reduce-scatter add). Single GPU.
"""

import ctypes
import json
import os
import statistics
import time

import torch
import torch_musa  # noqa: F401

N = 80_000_000  # bf16 elements -> 160 MB
REPEAT = 20


def timed(fn):
    torch.musa.synchronize()
    start = time.perf_counter()
    for _ in range(REPEAT):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - start) / REPEAT


def main():
    torch.musa.set_device(0)
    lib = ctypes.CDLL("libmusart.so")
    lib.musaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    src = torch.randn(N, dtype=torch.bfloat16, device="musa")
    dst = torch.empty_like(src)
    nbytes = src.numel() * src.element_size()
    stream_ptr = ctypes.c_void_p(torch.musa.current_stream().musa_stream)
    side = torch.musa.Stream()
    side_ptr = ctypes.c_void_p(side.musa_stream)

    def memcpy_cur():
        rc = lib.musaMemcpyAsync(ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(src.data_ptr()), nbytes, 3, stream_ptr)
        assert rc == 0, rc

    def memcpy_side():
        rc = lib.musaMemcpyAsync(ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(src.data_ptr()), nbytes, 3, side_ptr)
        assert rc == 0, rc

    def copy_():
        dst.copy_(src)

    def clone():
        return src.clone()

    def add():
        dst.add_(src)

    for fn in (memcpy_cur, memcpy_side, copy_, clone, add):
        for _ in range(3):
            fn()
    result = {"bytes": nbytes, "repeat": REPEAT}
    for name, fn in (("memcpy_cur", memcpy_cur), ("memcpy_side", memcpy_side), ("copy_", copy_), ("clone", clone), ("add_", add)):
        seconds = timed(fn)
        result[name] = {"ms": round(seconds * 1e3, 3), "GBps": round(nbytes / seconds / 1e9, 1)}
    print("PROBE_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
