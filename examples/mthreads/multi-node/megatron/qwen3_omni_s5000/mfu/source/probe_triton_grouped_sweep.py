"""Block/num_warps sweep for the device-offset grouped GEMM kernels (fc1 shape).

Goal: find out how close a Triton grouped GEMM can get to TE's per-expert loop (280 TFLOP/s on
fc1). The path only pays off if fwd+dgrad together stay near TE's ~5 ms per layer, because they
have to buy back a 12.2 ms host sync.
"""
import time

import torch
import triton

from probe_triton_grouped_v2 import (
    grouped_gemm_dgrad_kernel,
    grouped_gemm_fwd_kernel,
    reference_dgrad,
    reference_fwd,
)

DEV = "musa"
G = 32
BM_PAD = 128


def bench(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    torch.manual_seed(0)
    for name, K, N in (("fc1", 2048, 1536), ("fc2", 768, 2048)):
        per_expert = [2048 + BM_PAD * (i % 3) for i in range(G)]
        counts = torch.tensor(per_expert, device=DEV, dtype=torch.int32)
        padded = int(counts.sum().item())
        seg_ends = counts.cumsum(0).to(torch.int32)
        a = torch.randn(padded, K, device=DEV, dtype=torch.bfloat16) * 0.1
        b = torch.randn(G, K, N, device=DEV, dtype=torch.bfloat16) * 0.02
        w = b.transpose(1, 2).contiguous()
        grad_out = torch.randn(padded, N, device=DEV, dtype=torch.bfloat16) * 0.1

        ref = reference_fwd(a, b, per_expert)
        dref = reference_dgrad(grad_out, w, per_expert)
        flops = 2 * padded * K * N
        print(f"\n=== {name}: rows={padded} K={K} N={N} ({flops / 1e9:.0f} GFLOP per call) ===")

        best = []
        for block_m in (64, 128):
            for block_n in (128, 256):
                for block_k in (64, 128):
                    for warps in (4, 8):
                        try:
                            out = torch.empty(padded, N, device=DEV, dtype=torch.bfloat16)
                            grid = (triton.cdiv(padded, block_m), triton.cdiv(N, block_n))

                            def fwd():
                                grouped_gemm_fwd_kernel[grid](
                                    a, b, out, seg_ends,
                                    K=K, N=N, NUM_EXPERTS=G,
                                    stride_ak=a.stride(0), stride_be=b.stride(0),
                                    stride_bk=b.stride(1), stride_bn=b.stride(2),
                                    stride_ce=out.stride(0), stride_cn=out.stride(1),
                                    BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
                                    num_warps=warps,
                                )

                            out.zero_()
                            fwd()
                            torch.musa.synchronize()
                            err = (out.float() - ref.float()).abs().max().item()
                            if err > 5.0:          # bf16 accumulation noise bound
                                print(f"  fwd BM={block_m} BN={block_n} BK={block_k} w={warps}: WRONG err={err:.2f}")
                                continue
                            dt = bench(fwd)
                            best.append(("fwd", block_m, block_n, block_k, warps, dt, flops / dt / 1e12))
                        except Exception as exc:  # noqa: BLE001
                            print(f"  fwd BM={block_m} BN={block_n} BK={block_k} w={warps}: {type(exc).__name__}: {str(exc)[:80]}")

        for block_m in (64, 128):
            for block_k in (128, 256):
                for block_n in (128, 256):
                    for warps in (4, 8):
                        try:
                            dx = torch.empty(padded, K, device=DEV, dtype=torch.bfloat16)
                            grid = (triton.cdiv(padded, block_m), triton.cdiv(K, block_k))

                            def dgrad():
                                grouped_gemm_dgrad_kernel[grid](
                                    grad_out, w, dx, seg_ends,
                                    N=N, K=K, NUM_EXPERTS=G,
                                    stride_gn=grad_out.stride(0),
                                    stride_we=w.stride(0), stride_wn=w.stride(1), stride_wk=w.stride(2),
                                    stride_xe=dx.stride(0), stride_xn=dx.stride(1),
                                    BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
                                    num_warps=warps,
                                )

                            dx.zero_()
                            dgrad()
                            torch.musa.synchronize()
                            err = (dx.float() - dref.float()).abs().max().item()
                            if err > 5.0:
                                print(f"  dgrad BM={block_m} BK={block_k} BN={block_n} w={warps}: WRONG err={err:.2f}")
                                continue
                            dt = bench(dgrad)
                            best.append(("dgrad", block_m, block_n, block_k, warps, dt, flops / dt / 1e12))
                        except Exception as exc:  # noqa: BLE001
                            print(f"  dgrad BM={block_m} BK={block_k} BN={block_n} w={warps}: {type(exc).__name__}: {str(exc)[:80]}")

        for kind, bm, bn, bk, wp, dt, tf in sorted(best, key=lambda t: t[5])[:4]:
            print(f"  best {kind}: BM={bm} BN={bn} BK={bk} warps={wp} -> {dt * 1e3:6.2f} ms  {tf:5.0f} TFLOP/s")


if __name__ == "__main__":
    main()
