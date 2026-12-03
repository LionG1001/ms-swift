"""Does TE's fp8 path work for Linear / GroupedLinear on MUSA when used selectively
(fp8_autocast around the module, no fused RMSNorm involved)?

Run in the training image with one GPU:
  -c "python3 source/probe_fp8_te.py"
"""
import time

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format

dev = "musa"
PEAK = 460.0


def bench(fn, n=20, warm=3):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n


def tf(m, k, n, dt):
    return 2 * m * k * n / dt / 1e12


M, K, N = 8192, 2048, 2048
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)

lin = te.Linear(K, N, params_dtype=torch.bfloat16).to(dev)
dt_bf = bench(lambda: lin(x))
y_bf = lin(x)
print(f"TE Linear bf16        {dt_bf * 1e3:7.2f} ms  {tf(M, K, N, dt_bf):7.1f} TFLOP/s")

recipe = DelayedScaling(fp8_format=Format.E4M3)


def run_fp8():
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
        return lin(x)


try:
    dt_f8 = bench(run_fp8)
    y_f8 = run_fp8()
    diff = (y_f8.float() - y_bf.float()).abs().max().item()
    rel = diff / y_bf.float().abs().max().item()
    print(f"TE Linear fp8         {dt_f8 * 1e3:7.2f} ms  {tf(M, K, N, dt_f8):7.1f} TFLOP/s "
          f"(speedup {dt_bf / dt_f8:.2f}x)  max|diff| {diff:.4f} (rel {rel:.2e})")
except Exception as exc:  # noqa: BLE001
    print(f"TE Linear fp8 FAILED: {type(exc).__name__}: {str(exc)[:200]}")

# --- grouped linear (MoE experts) ---
NG, GIN, GOUT = 32, 2048, 1408
splits = [256] * NG
xg = torch.randn(sum(splits), GIN, device=dev, dtype=torch.bfloat16)
gl = te.GroupedLinear(NG, GIN, GOUT, params_dtype=torch.bfloat16).to(dev)


def run_gl(enable):
    def f():
        if enable:
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                return gl(xg, splits)
        return gl(xg, splits)

    return f


try:
    dtg_bf = bench(run_gl(False))
    yg_bf = gl(xg, splits)
    print(f"TE GroupedLinear bf16 {dtg_bf * 1e3:7.2f} ms  {tf(sum(splits), GIN, GOUT * NG, dtg_bf):7.1f} TFLOP/s (aggregate)")
except Exception as exc:  # noqa: BLE001
    print(f"TE GroupedLinear bf16 FAILED: {type(exc).__name__}: {str(exc)[:160]}")
    raise SystemExit

try:
    dtg_f8 = bench(run_gl(True))
    yg_f8 = run_gl(True)()
    d = (yg_f8.float() - yg_bf.float()).abs().max().item()
    print(f"TE GroupedLinear fp8  {dtg_f8 * 1e3:7.2f} ms  {tf(sum(splits), GIN, GOUT * NG, dtg_f8):7.1f} TFLOP/s "
          f"(speedup {dtg_bf / dtg_f8:.2f}x)  max|diff| {d:.4f}")
except Exception as exc:  # noqa: BLE001
    print(f"TE GroupedLinear fp8 FAILED: {type(exc).__name__}: {str(exc)[:220]}")

# --- what a Megatron-style forward looks like with fp8 on the expert GEMM only ---
print("\nnote: Megatron passes m_splits as List[int]; fp8 requires the same host-side list.")
