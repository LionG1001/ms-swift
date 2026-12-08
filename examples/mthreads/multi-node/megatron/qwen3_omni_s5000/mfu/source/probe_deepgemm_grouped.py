"""DeepGEMM (MUSA port in the training image) bf16 grouped GEMM on the MoE shapes of this run.

Why: TE's grouped GEMM needs m_splits on the host, which is the per-layer counts.cpu() in
dispatch_postprocess -- the largest wall on both the two-node and the four-node runs (0.26-0.37 s
of CPU-blocked time per micro-batch per stage). DeepGEMM's grouped GEMMs take the group
boundaries from device memory (m_indices / masked_m), so the question is whether the port is fast
enough on S5000 to replace TE's kernels and whether its launch is free of host synchronisation.

Shapes per rank per MoE layer with EP4 (one sequence of 8192 tokens per rank per micro-batch,
AllGather over 4 ranks, top-8 of 128 experts, 32 experts per rank):
  rows = 4 * 8192 * 8 / 4 = 65536 (token, expert) pairs on ~2048 rows per expert
  fc1: [rows, 2048] x [32, 1536, 2048] -> [rows, 1536]   (gated SwiGLU, 2 x 768)
  fc2: [rows,  768] x [32, 2048,  768] -> [rows, 2048]
TE's grouped GEMM measured 264 TFLOP/s on these shapes (12/05).

Run inside the image on one GPU:
  docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
      --entrypoint bash -v <nfs>:/repro <image> -c "python3 /repro/source/probe_deepgemm_grouped.py"
"""
import statistics
import time

import torch
import torch_musa  # noqa: F401
import deep_gemm

dev = torch.device("musa:0")
G, ROWS, K1, N1, K2, N2 = 32, 65536, 2048, 1536, 768, 2048
ITERS = 20


def rows_per_group(skew):
    """Balanced (2048 each) or skewed like the measured routing (hottest expert 7.6x the mean)."""
    if not skew:
        return [ROWS // G] * G
    hot = 7.6 * ROWS / G
    rest = (ROWS - hot) / (G - 1)
    return [int(hot)] + [int(rest)] * (G - 1)


def contiguous_case(skew):
    align = deep_gemm.get_mk_alignment_for_contiguous_layout()
    ms = rows_per_group(skew)
    padded = [(m + align - 1) // align * align for m in ms]
    m_sum = sum(padded)
    idx = torch.full((m_sum,), -1, dtype=torch.int32, device=dev)
    a1 = torch.randn(m_sum, K1, device=dev, dtype=torch.bfloat16)
    a2 = torch.randn(m_sum, K2, device=dev, dtype=torch.bfloat16)
    off = 0
    for g, (m, p) in enumerate(zip(ms, padded)):
        idx[off:off + m] = g
        off += p
    return m_sum, sum(ms), idx, a1, a2


def bench(name, call, flops):
    for _ in range(3):
        call()
    torch.musa.synchronize()
    ts = []
    for _ in range(ITERS):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); call(); e1.record()
        torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1))
    gpu_ms = statistics.median(ts)
    # Host blocking: issue the calls back to back and measure the CPU time per call before any
    # synchronisation. Async launch -> tens of microseconds; a hidden sync -> about the GPU time.
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        call()
    cpu_ms = (time.perf_counter() - t0) / ITERS * 1e3
    torch.musa.synchronize()
    print(f"{name:44s} gpu {gpu_ms:7.2f} ms  {flops / (gpu_ms / 1e3) / 1e12:6.1f} TFLOP/s   cpu-per-call {cpu_ms:7.2f} ms", flush=True)
    return gpu_ms, cpu_ms


print(f"alignment for contiguous layout: {deep_gemm.get_mk_alignment_for_contiguous_layout()}", flush=True)
for skew in (False, True):
    m_sum, real, idx, a1, a2 = contiguous_case(skew)
    b1 = torch.randn(G, N1, K1, device=dev, dtype=torch.bfloat16)
    b2 = torch.randn(G, N2, K2, device=dev, dtype=torch.bfloat16)
    d1 = torch.empty(m_sum, N1, device=dev, dtype=torch.bfloat16)
    d2 = torch.empty(m_sum, N2, device=dev, dtype=torch.bfloat16)
    f1 = 2 * real * K1 * N1
    f2 = 2 * real * K2 * N2
    tag = "skewed (hot 7.6x)" if skew else "balanced"
    print(f"--- contiguous, {tag}: rows {real}, padded {m_sum}", flush=True)
    bench(f"deep_gemm contiguous fc1 [{m_sum},{K1}]x[{G},{N1},{K1}]",
          lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a1, b1, d1, idx), f1)
    bench(f"deep_gemm contiguous fc2 [{m_sum},{K2}]x[{G},{N2},{K2}]",
          lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a2, b2, d2, idx), f2)

    # masked layout: per-group fixed maximum, valid length read from device memory
    cap = int(7.6 * ROWS / G)  # must hold the hottest expert
    am1 = torch.randn(G, cap, K1, device=dev, dtype=torch.bfloat16)
    am2 = torch.randn(G, cap, K2, device=dev, dtype=torch.bfloat16)
    dm1 = torch.empty(G, cap, N1, device=dev, dtype=torch.bfloat16)
    dm2 = torch.empty(G, cap, N2, device=dev, dtype=torch.bfloat16)
    ms = rows_per_group(skew)
    masked_m = torch.tensor(ms, dtype=torch.int32, device=dev)
    print(f"--- masked, {tag}: capacity {cap} per expert", flush=True)
    bench(f"deep_gemm masked fc1 (valid rows {real})",
          lambda: deep_gemm.m_grouped_bf16_gemm_nt_masked(am1, b1, dm1, masked_m, ROWS // G), f1)
    bench(f"deep_gemm masked fc2 (valid rows {real})",
          lambda: deep_gemm.m_grouped_bf16_gemm_nt_masked(am2, b2, dm2, masked_m, ROWS // G), f2)

# Reference: one plain GEMM with the same total FLOPs as fc1 (what the hardware does at this K, N)
m_sum, real, idx, a1, a2 = contiguous_case(False)
w = torch.randn(K1, N1, device=dev, dtype=torch.bfloat16)
bench(f"plain mm reference [{real},{K1}]x[{K1},{N1}]",
      lambda: a1[:real] @ w, 2 * real * K1 * N1)
