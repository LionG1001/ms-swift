"""What bf16 GEMM rate can this S5000 actually sustain? (the MFU denominator)

Every MFU number in this campaign divides by 460 TFLOP/s (datasheet bf16 dense). Two things were
never checked: (1) whether a large square GEMM reaches it, and (2) what the MoE expert shapes
reach. If the real ceiling is lower than 460 the MFU figures are overstated; if a different
tile/shape reaches higher, the expert GEMM at 264 TFLOP/s is further from the ceiling than the
"57% of peak" I assumed.

Pure mublas via torch.matmul on bf16, square and the two expert shapes, best of N with a warm
cache. Also e4m3 scaled_mm for reference.
"""
import time

import torch

dev = "musa"
torch.manual_seed(0)


def best_tflops(m, k, n, dtype=torch.bfloat16, reps=12, warm=4, fn=None):
    a = torch.randn(m, k, device=dev, dtype=dtype)
    b = torch.randn(k, n, device=dev, dtype=dtype)
    run = fn or (lambda: a @ b)
    for _ in range(warm):
        run()
    torch.musa.synchronize()
    best = 1e9
    for _ in range(reps):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); run(); e1.record()
        torch.musa.synchronize()
        best = min(best, e0.elapsed_time(e1))
    return 2.0 * m * k * n / (best / 1e3) / 1e12


print(f"torch {torch.__version__}, device {torch.musa.get_device_name(0)}")
for m in (4096, 8192, 16384):
    print(f"square {m}^3 bf16        : {best_tflops(m, m, m):6.1f} TFLOP/s")

# expert fc1: rows x 2048 x 1536 ; fc2: rows x 768 x 2048 (dense equivalents)
for rows in (8192, 16384, 32768, 65536):
    print(f"fc1 {rows}x2048x1536 bf16   : {best_tflops(rows, 2048, 1536):6.1f} TFLOP/s")
for rows in (8192, 16384, 32768, 65536):
    print(f"fc2 {rows}x768x2048 bf16   : {best_tflops(rows, 768, 2048):6.1f} TFLOP/s")

# attention-like batched GEMM: [B, T, 4096] x [B, 4096, T] small-K shapes
B, T, H = 32, 512, 128
q = torch.randn(B, T, H, device=dev, dtype=torch.bfloat16)
k = torch.randn(B, H, T, device=dev, dtype=torch.bfloat16)
def bmm():
    return torch.bmm(q, k)
best = 1e9
for _ in range(8):
    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record(); bmm(); e1.record(); torch.musa.synchronize()
    best = min(best, e0.elapsed_time(e1))
print(f"bmm 32x(512x128x512) bf16 : {2.0 * B * T * H * T / (best / 1e3) / 1e12:6.1f} TFLOP/s")
