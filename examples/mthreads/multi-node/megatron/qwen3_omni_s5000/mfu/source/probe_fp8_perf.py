"""Measure fp8 vs bf16 GEMM throughput (TE Linear + torch._scaled_mm) on S5000, and list
the fp8 knobs of swift/Megatron.

Run inside the training image with one GPU, e.g.
  -c "python3 source/probe_fp8_perf.py"
"""
import time

import torch

dev = "musa"
PEAK_BF16 = 460.0


def bench(fn, n=20, warm=3):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n


def tflops(m, k, n, dt):
    return 2 * m * k * n / dt / 1e12


M = K = N = 4096
print(f"GEMM {M}x{K}x{N}")

a_bf = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
b_bf = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
dt = bench(lambda: a_bf @ b_bf)
print(f"  bf16 mm           {dt * 1e3:7.2f} ms  {tflops(M, K, N, dt):7.1f} TFLOP/s ({100 * tflops(M, K, N, dt) / PEAK_BF16:.0f}% of 460)")

a8 = a_bf.to(torch.float8_e4m3fn)
b8 = b_bf.t().contiguous().t().to(torch.float8_e4m3fn)
sa = torch.ones(1, device=dev, dtype=torch.float32)
sb = torch.ones(1, device=dev, dtype=torch.float32)
dt = bench(lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
print(f"  fp8 _scaled_mm    {dt * 1e3:7.2f} ms  {tflops(M, K, N, dt):7.1f} TFLOP/s ({100 * tflops(M, K, N, dt) / PEAK_BF16:.0f}% of bf16 peak)")

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

x = torch.randn(8192, K, device=dev, dtype=torch.bfloat16)


def make(lin, enabled):
    def run():
        if enabled:
            with te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling(fp8_format=Format.E4M3)):
                return lin(x)
        return lin(x)

    return run


lin_bf = te.Linear(K, N, params_dtype=torch.bfloat16).to(dev)
dt = bench(make(lin_bf, False))
print(f"  TE Linear bf16    {dt * 1e3:7.2f} ms  {tflops(8192, K, N, dt):7.1f} TFLOP/s (8192 rows)")

lin_fp8 = te.Linear(K, N, params_dtype=torch.bfloat16).to(dev)
dt = bench(make(lin_fp8, True))
print(f"  TE Linear fp8     {dt * 1e3:7.2f} ms  {tflops(8192, K, N, dt):7.1f} TFLOP/s (8192 rows)")

print("\n--- swift fp8 args ---")
import subprocess

for pat, path in (("fp8", "/usr/local/lib/python3.12/site-packages/swift/megatron/arguments/megatron_args.py"),
                  ("fp8", "/home/Megatron-LM/megatron/training/arguments.py")):
    out = subprocess.run(["grep", "-n", pat, path], capture_output=True, text=True)
    lines = [ln for ln in out.stdout.splitlines() if "fp8" in ln.lower()]
    print(f"{path.split('/')[-1]}: {len(lines)} hits")
    for ln in lines[:10]:
        print("   ", ln[:150])
