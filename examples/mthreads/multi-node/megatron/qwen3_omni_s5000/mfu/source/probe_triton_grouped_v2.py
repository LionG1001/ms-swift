"""Device-offset grouped GEMM in Triton: forward and dgrad, benchmarked against TE.

Segments are padded to BLOCK_M so that a row block never straddles two experts; the expert
of a block is then a single device-side lookup (compare the block's first row against the
cumulative padded offsets). No host involvement anywhere.

Shapes from the real MoE layer (one micro-batch, AllGather dispatcher gathers all EP ranks):
  rows ~ 65k, fc1: K=2048 N=1536, fc2: K=768 N=2048.

TE's per-expert loop reaches 264 TFLOP/s on fc1 (1.56 ms), so this needs to land in the
same ballpark: at ~150 TFLOP/s the four grouped GEMMs per layer cost ~2x TE's, which is
still much cheaper than the 12.2 ms host sync they remove (see the round-4 analysis).
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def grouped_gemm_fwd_kernel(
    A_ptr, B_ptr, C_ptr, offs_ptr,
    K: tl.constexpr, N: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    stride_ak, stride_be, stride_bk, stride_bn, stride_ce, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row0 = pid_m * BLOCK_M
    # Expert owning this padded block: last offset <= row0. Offsets are the padded cumulative
    # segment ends, loaded from device memory.
    e_arange = tl.arange(0, 32)
    seg_ends = tl.load(offs_ptr + e_arange, mask=e_arange < NUM_EXPERTS, other=0)
    e = tl.sum((seg_ends <= row0).to(tl.int32))
    e = tl.maximum(e, 0)

    offs_m = row0 + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_ak + offs_k[None, :],
            mask=offs_k[None, :] < K, other=0.0,
        )
        b = tl.load(
            B_ptr + e * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0,
        )
        acc += tl.dot(a, b)
    tl.store(
        C_ptr + offs_m[:, None] * stride_ce + offs_n[None, :] * stride_cn,
        acc.to(C_ptr.dtype.element_ty),
        mask=offs_n[None, :] < N,
    )


@triton.jit
def grouped_gemm_dgrad_kernel(
    G_ptr, W_ptr, DX_ptr, offs_ptr,
    N: tl.constexpr, K: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    stride_gn, stride_we, stride_wn, stride_wk, stride_xe, stride_xn,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """dx[m, k] = grad_out[m, :] @ W[e, :, k]  (contraction over N)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)          # tile over K of dx
    row0 = pid_m * BLOCK_M
    e_arange = tl.arange(0, 32)
    seg_ends = tl.load(offs_ptr + e_arange, mask=e_arange < NUM_EXPERTS, other=0)
    e = tl.sum((seg_ends <= row0).to(tl.int32))
    e = tl.maximum(e, 0)

    offs_m = row0 + tl.arange(0, BLOCK_M)
    offs_k = pid_n * BLOCK_K + tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n0 in tl.range(0, N, BLOCK_N):
        idx_n = n0 + tl.arange(0, BLOCK_N)
        g = tl.load(
            G_ptr + offs_m[:, None] * stride_gn + idx_n[None, :],
            mask=idx_n[None, :] < N, other=0.0,
        )
        w = tl.load(
            W_ptr + e * stride_we + idx_n[:, None] * stride_wn + offs_k[None, :],
            mask=(idx_n[:, None] < N) & (offs_k[None, :] < K), other=0.0,
        )
        acc += tl.dot(g, w)
    tl.store(
        DX_ptr + (row0 + tl.arange(0, BLOCK_M))[:, None] * stride_xe + offs_k[None, :] * stride_xn,
        acc.to(DX_ptr.dtype.element_ty),
        mask=offs_k[None, :] < K,
    )


def _grid(padded_rows, n, block_m, block_n):
    return (triton.cdiv(padded_rows, block_m), triton.cdiv(n, block_n))


def grouped_fwd(a, b, seg_ends, num_experts, block_m=128, block_n=128, block_k=64):
    padded, k = a.shape
    n = b.shape[2]
    out = torch.empty(padded, n, device=a.device, dtype=a.dtype)
    grouped_gemm_fwd_kernel[_grid(padded, n, block_m, block_n)](
        a, b, out, seg_ends,
        K=k, N=n, NUM_EXPERTS=num_experts,
        stride_ak=a.stride(0), stride_be=b.stride(0), stride_bk=b.stride(1), stride_bn=b.stride(2),
        stride_ce=out.stride(0), stride_cn=out.stride(1),
        BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
    )
    return out


def grouped_dgrad(g, w, seg_ends, num_experts, block_m=128, block_n=128, block_k=64):
    """g: [P, N] grad_out, w: [G, N, K], returns dx [P, K]."""
    padded, n = g.shape
    k = w.shape[2]
    dx = torch.empty(padded, k, device=g.device, dtype=g.dtype)
    grouped_gemm_dgrad_kernel[_grid(padded, k, block_m, block_k)](
        g, w, dx, seg_ends,
        N=n, K=k, NUM_EXPERTS=num_experts,
        stride_gn=g.stride(0), stride_we=w.stride(0), stride_wn=w.stride(1), stride_wk=w.stride(2),
        stride_xe=dx.stride(0), stride_xn=dx.stride(1),
        BLOCK_M=block_m, BLOCK_K=block_k, BLOCK_N=block_n,
    )
    return dx


def make_padded(counts, block_m=128):
    """Padded cumulative segment ends (device) for counts that are already multiples of block_m."""
    return counts.cumsum(0).to(torch.int32)


def reference_fwd(a, b, counts):
    out = torch.empty(a.shape[0], b.shape[2], device=a.device, dtype=a.dtype)
    start = 0
    for e in range(len(counts)):
        n = int(counts[e])
        if n:
            out[start:start + n] = a[start:start + n] @ b[e]
        start += n
    return out


def reference_dgrad(g, w, counts):
    dx = torch.empty(g.shape[0], w.shape[2], device=g.device, dtype=g.dtype)
    start = 0
    for e in range(len(counts)):
        n = int(counts[e])
        if n:
            dx[start:start + n] = g[start:start + n] @ w[e]
        start += n
    return dx


def main():
    dev = "musa"
    G = 32
    torch.manual_seed(0)
    BM = 128
    # Each expert gets a multiple of BM rows, like the padded permute would produce.
    for name, K, N in (("fc1", 2048, 1536), ("fc2", 768, 2048)):
        per_expert = [2048 + BM * (i % 3) for i in range(G)]   # 2048..2304, BM aligned
        counts = torch.tensor(per_expert, device=dev, dtype=torch.int32)
        padded = int(counts.sum().item())
        seg_ends = make_padded(counts)
        a = (torch.randn(padded, K, device=dev, dtype=torch.bfloat16) * 0.1)
        b = (torch.randn(G, K, N, device=dev, dtype=torch.bfloat16) * 0.02)

        ref = reference_fwd(a, b, per_expert)
        got = grouped_fwd(a, b, seg_ends, G)
        torch.musa.synchronize()
        d = (ref.float() - got.float()).abs().max().item()
        s = ref.float().abs().max().item() or 1.0
        print(f"{name} fwd: rows={padded} K={K} N={N} max|diff|={d:.4f} (rel {d / s:.2e})")

        w = b.transpose(1, 2).contiguous()                        # [G, N, K]
        grad_out = torch.randn(padded, N, device=dev, dtype=torch.bfloat16) * 0.1
        gref = reference_dgrad(grad_out, w, per_expert)
        ggot = grouped_dgrad(grad_out, w, seg_ends, G, block_k=128)
        torch.musa.synchronize()
        dg = (gref.float() - ggot.float()).abs().max().item()
        sg = gref.float().abs().max().item() or 1.0
        print(f"{name} dgrad: max|diff|={dg:.4f} (rel {dg / sg:.2e})")

        def bench(fn, n=10, warm=3):
            for _ in range(warm):
                fn()
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.musa.synchronize()
            return (time.perf_counter() - t0) / n

        dt_f = bench(lambda: grouped_fwd(a, b, seg_ends, G))
        dt_d = bench(lambda: grouped_dgrad(grad_out, w, seg_ends, G, block_k=128))
        flops = 2 * padded * K * N
        print(f"  fwd  {dt_f * 1e3:6.2f} ms ({flops / dt_f / 1e12:5.0f} TFLOP/s)   "
              f"dgrad {dt_d * 1e3:6.2f} ms ({flops / dt_d / 1e12:5.0f} TFLOP/s)")

        try:
            import transformer_engine.pytorch as te

            fc = te.GroupedLinear(G, K, N, params_dtype=torch.bfloat16, bias=False).to(dev)
            with torch.no_grad():
                for i in range(G):
                    getattr(fc, f"weight{i}").copy_(b[i].transpose(0, 1))
            splits = per_expert
            dt_te = bench(lambda: fc(a, splits))
            print(f"  TE   {dt_te * 1e3:6.2f} ms ({flops / dt_te / 1e12:5.0f} TFLOP/s)")
        except Exception as exc:  # noqa: BLE001
            print(f"  TE reference unavailable: {type(exc).__name__}: {str(exc)[:100]}")


if __name__ == "__main__":
    main()
