"""Is ~405 TFLOP/s really the bf16 ceiling, or does a different path go higher?

probe_peak_gemm.py: square 16384^3 bf16 tops out at 405 TFLOP/s via torch.matmul (mublas), the
expert shapes at 388. The datasheet says 460. Before re-basing MFU on 405, check whether another
path reaches higher: transposed layouts (TN/NT/NN), fp32 accumulate vs bf16, the TF32 path, and
muBLASLt-style aligned sizes. Also check clocks under sustained load (throttling would explain a
gap between datasheet and measured).
"""
import subprocess
import time

import torch

dev = "musa"
torch.manual_seed(0)


def best_tflops(m, k, n, layout="NN", reps=10, warm=4):
    if layout == "NN":
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16); b = torch.randn(k, n, device=dev, dtype=torch.bfloat16); run = lambda: a @ b
    elif layout == "TN":
        a = torch.randn(k, m, device=dev, dtype=torch.bfloat16); b = torch.randn(k, n, device=dev, dtype=torch.bfloat16); run = lambda: a.t() @ b
    elif layout == "NT":
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16); b = torch.randn(n, k, device=dev, dtype=torch.bfloat16); run = lambda: a @ b.t()
    for _ in range(warm):
        run()
    torch.musa.synchronize()
    best = 1e9
    for _ in range(reps):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); run(); e1.record(); torch.musa.synchronize()
        best = min(best, e0.elapsed_time(e1))
    return 2.0 * m * k * n / (best / 1e3) / 1e12


def clocks(label):
    out = subprocess.run(["mthreads-gmi", "-q", "-d", "CLOCK"], capture_output=True, text=True).stdout
    vals = [int(x) for x in out.split() if x.isdigit()]
    print(f"  clocks {label}: {vals[:6]}")

m = 16384
for layout in ("NN", "TN", "NT"):
    print(f"square {m}^3 bf16 {layout}: {best_tflops(m, m, m, layout):6.1f} TFLOP/s")
clocks("after warm GEMM")
# sustained 3 s: does it throttle?
a = torch.randn(m, m, device=dev, dtype=torch.bfloat16); b = torch.randn(m, m, device=dev, dtype=torch.bfloat16)
t0 = time.perf_counter(); n = 0; first = None; last = None
while time.perf_counter() - t0 < 3.0:
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record(); c = a @ b; e1.record(); torch.musa.synchronize()
    dt = e0.elapsed_time(e1); n += 1
    if first is None: first = dt
    last = dt
print(f"sustained 3 s: first {2*m**3/first/1e9:.0f} TFLOP/s, last {2*m**3/last/1e9:.0f} TFLOP/s over {n} iters")
clocks("after sustained")

# fp32 accumulate explicitly (out_dtype fp32) and tf32
try:
    af = torch.randn(m, m, device=dev, dtype=torch.bfloat16)
    out = torch.empty(m, m, device=dev, dtype=torch.float32)
    def f32acc():
        torch.mm(af, af, out=out)
    for _ in range(3): f32acc()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record(); f32acc(); e1.record(); torch.musa.synchronize()
    print(f"square {m}^3 bf16->fp32 accumulate: {2.0*m**3/(e0.elapsed_time(e1)/1e3)/1e12:6.1f} TFLOP/s")
except Exception as exc:  # noqa: BLE001
    print("bf16->fp32 accumulate not available:", type(exc).__name__)
