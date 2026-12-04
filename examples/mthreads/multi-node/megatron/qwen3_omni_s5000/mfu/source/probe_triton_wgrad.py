"""Grouped weight-gradient kernel in Triton (v2): tl.dot tiling, correct expert offset.

W_e += A_e^T @ G_e with A_e: [n_e, K], G_e: [n_e, N] (variable n_e per expert), i.e. the
contraction dimension is grouped. Reference is a per-expert mublas GEMM loop.

Run inside the training image with one GPU.
"""
import time

import torch
import triton
import triton.language as tl

dev = "musa"
T, K, N, E = 16384, 2048, 1408, 32


@triton.jit
def grouped_wgrad_kernel(
    A_ptr, G_ptr, W_ptr, offs_ptr,
    K: tl.constexpr, N: tl.constexpr,
    stride_ae, stride_ak, stride_ge, stride_gn,
    stride_we, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    e = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)

    start = tl.load(offs_ptr + e)
    end = tl.load(offs_ptr + e + 1)

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for m in tl.range(start, end, BLOCK_M):
        rows = m + tl.arange(0, BLOCK_M)
        row_mask = rows < end
        a = tl.load(
            A_ptr + rows[:, None] * stride_ae + offs_k[None, :] * stride_ak,
            mask=row_mask[:, None] & (offs_k[None, :] < K), other=0.0,
        )                                                                   # [BM, BK]
        g = tl.load(
            G_ptr + rows[:, None] * stride_ge + offs_n[None, :] * stride_gn,
            mask=row_mask[:, None] & (offs_n[None, :] < N), other=0.0,
        )                                                                   # [BM, BN]
        acc += tl.dot(tl.trans(a), g)                                       # [BK, BN]

    tl.store(
        W_ptr + e * stride_we + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
        acc.to(W_ptr.dtype.element_ty),
        mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
    )


def reference_wgrad(a, g, counts):
    out = torch.zeros(E, K, N, device=a.device, dtype=torch.float32)
    start = 0
    for e in range(E):
        n = int(counts[e])
        if n:
            out[e] = a[start:start + n].float().T @ g[start:start + n].float()
        start += n
    return out


def main():
    torch.manual_seed(0)
    raw = 0.2 + torch.rand(E).numpy() ** 3 * 5.0          # skew like the fixture (max/mean ~3.5)
    counts = (raw * (T / raw.sum())).round().astype("int64")
    counts[-1] += T - counts.sum()
    print(f"counts: min={counts.min()} max={counts.max()} mean={counts.mean():.0f} "
          f"max/mean={counts.max() / counts.mean():.1f}")

    offs = torch.zeros(E + 1, device=dev, dtype=torch.int32)
    offs[1:] = torch.tensor(counts, device=dev, dtype=torch.int32).cumsum(0)

    a = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    g = torch.randn(T, N, device=dev, dtype=torch.bfloat16)
    ref = reference_wgrad(a, g, counts).to(torch.bfloat16)
    W = torch.zeros(E, K, N, device=dev, dtype=torch.bfloat16)

    def make_kernel(BM, BK, BN):
        grid = (E, triton.cdiv(K, BK), triton.cdiv(N, BN))

        def run():
            grouped_wgrad_kernel[grid](
                a, g, W, offs,
                K=K, N=N,
                stride_ae=a.stride(0), stride_ak=a.stride(1),
                stride_ge=g.stride(0), stride_gn=g.stride(1),
                stride_we=W.stride(0), stride_wk=W.stride(1), stride_wn=W.stride(2),
                BLOCK_M=BM, BLOCK_K=BK, BLOCK_N=BN,
            )

        return run

    for (bm, bk, bn) in ((64, 64, 64), (64, 128, 128), (32, 128, 128)):
        run = make_kernel(bm, bk, bn)
        try:
            W.zero_()
            run()
            torch.musa.synchronize()
        except Exception as exc:  # noqa: BLE001
            print(f"BM={bm} BK={bk} BN={bn}: FAILED {type(exc).__name__}: {str(exc)[:200]}")
            continue
        diff = (W.float() - ref.float()).abs().max().item()
        scale = ref.float().abs().max().item() or 1.0
        n_iter = 5
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            run()
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) / n_iter
        flops = 2 * T * K * N
        print(f"BM={bm} BK={bk} BN={bn}: max|diff|={diff:.3f} (rel {diff / scale:.1e})  "
              f"{dt * 1e3:7.2f} ms  {flops / dt / 1e12:.0f} TFLOP/s")

    n_iter = 5
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        reference_wgrad(a, g, counts)
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / n_iter
    print(f"reference (per-expert mublas loop): {dt * 1e3:7.2f} ms  {2 * T * K * N / dt / 1e12:.0f} TFLOP/s")


if __name__ == "__main__":
    main()
