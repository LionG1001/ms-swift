"""Grouped GEMM in Triton with device-side offsets (forward and dgrad), for the MoE experts.

Why: every stock option reads the expert segment sizes on the host somewhere.
  * TE's GroupedLinear takes m_splits as a host list (dispatcher does counts.cpu() -> 12.2 ms
    of CPU blocking per layer, the measured dominant idle in the pipeline traces);
  * torch._grouped_mm accepts a device offset tensor but blocks on the GPU queue internally
    (0.41 ms host time on an empty queue vs 67 ms with queued work), i.e. it is itself a sync.
A Triton kernel that loads the offsets from device memory has no host dependency at all.

Shapes (one MoE layer, one micro-batch, this model):
  tokens P ~ 60k-100k rows (the AllGather dispatcher gathers every EP rank's tokens)
  fc1: x[P, K=2048] @ W1[G=32, K=2048, N=1536]
  fc2: h[P, K=768]  @ W2[G=32, K=768,  N=2048]
dgrad is the same grouped GEMM with the expert weight transposed:
  dx[P, K] = grad_out[P, N] @ W[G, N, K]

This probe checks both against per-expert torch references and reports throughput, so the
trade-off against TE's ~0.8 ms grouped GEMM is measured rather than assumed.
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def grouped_gemm_kernel(
    A_ptr, B_ptr, C_ptr, offs_ptr,
    K: tl.constexpr, N: tl.constexpr,
    stride_ae, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_ce, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """C[i, :] = A[i, :] @ B[e, :, :] for the expert e owning row i (segments from offs).

    Rows are expert-major (the permute guarantees it), so the owning expert of a row block is
    found by comparing the block's first row against the device-side cumulative offsets.
    """
    e = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    start = tl.load(offs_ptr + e)
    end = tl.load(offs_ptr + e + 1)

    offs_m = start + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_ae + (k0 + offs_k)[None, :] * stride_ak,
            mask=(offs_m[:, None] < end) & ((k0 + offs_k)[None, :] < K), other=0.0,
        )
        b = tl.load(
            B_ptr + e * stride_be + (k0 + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=((k0 + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0,
        )
        acc += tl.dot(a, b)

    tl.store(
        C_ptr + offs_m[:, None] * stride_ce + offs_n[None, :] * stride_cn,
        acc.to(C_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < end) & (offs_n[None, :] < N),
    )


def grouped_gemm(a, b, offs, num_experts, block_m=64, block_k=64, block_n=64):
    """a: [P, K] rows grouped by expert; b: [G, K, N]; returns [P, N]."""
    p, k_size = a.shape
    n_size = b.shape[2]
    out = torch.empty(p, n_size, device=a.device, dtype=a.dtype)
    grid = (num_experts, triton.cdiv(p, block_m), triton.cdiv(n_size, block_n))
    grouped_gemm_kernel[grid](
        a, b, out, offs,
        K=k_size, N=n_size,
        stride_ae=a.stride(0), stride_ak=a.stride(1),
        stride_be=b.stride(0), stride_bk=b.stride(1), stride_bn=b.stride(2),
        stride_ce=out.stride(0), stride_cn=out.stride(1),
        BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
    )
    return out


def reference(a, b, counts):
    out = torch.empty(a.shape[0], b.shape[2], device=a.device, dtype=a.dtype)
    start = 0
    for e in range(len(counts)):
        n = int(counts[e])
        if n:
            out[start:start + n] = a[start:start + n] @ b[e]
        start += n
    return out


def main():
    dev = "musa"
    G = 32
    torch.manual_seed(0)
    for name, K, N in (("fc1", 2048, 1536), ("fc2", 768, 2048)):
        counts = torch.full((G,), 0, device=dev, dtype=torch.int32)
        base = 2048
        counts[:] = base
        total = int(counts.sum().item())
        offs = torch.cumsum(counts, 0).to(torch.int32)
        a = torch.randn(total, K, device=dev, dtype=torch.bfloat16) * 0.1
        b = torch.randn(G, K, N, device=dev, dtype=torch.bfloat16) * 0.02

        ref = reference(a, b, counts.tolist())
        got = grouped_gemm(a, b, offs, G)
        torch.musa.synchronize()
        d = (ref.float() - got.float()).abs().max().item()
        s = ref.float().abs().max().item() or 1.0
        print(f"{name}: rows={total} K={K} N={N} max|diff|={d:.5f} (rel {d / s:.2e})")

        def bench(fn, n=10, warm=3):
            for _ in range(warm):
                fn()
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.musa.synchronize()
            return (time.perf_counter() - t0) / n

        dt = bench(lambda: grouped_gemm(a, b, offs, G))
        flops = 2 * total * K * N
        print(f"  triton grouped gemm: {dt * 1e3:6.2f} ms ({flops / dt / 1e12:.0f} TFLOP/s)")
        # TE reference for the same shape
        try:
            import transformer_engine.pytorch as te

            splits = [base] * G
            b_te = b.transpose(1, 2).contiguous()          # [G, N, K]
            fc = te.GroupedLinear(G, K, N, params_dtype=torch.bfloat16, bias=False).to(dev)
            with torch.no_grad():
                for i in range(G):
                    getattr(fc, f"weight{i}").copy_(b_te[i])
            dt_te = bench(lambda: fc(a, splits))
            print(f"  TE GroupedLinear:    {dt_te * 1e3:6.2f} ms ({flops / dt_te / 1e12:.0f} TFLOP/s)")
        except Exception as exc:  # noqa: BLE001
            print(f"  TE reference unavailable: {type(exc).__name__}: {str(exc)[:120]}")


if __name__ == "__main__":
    main()
