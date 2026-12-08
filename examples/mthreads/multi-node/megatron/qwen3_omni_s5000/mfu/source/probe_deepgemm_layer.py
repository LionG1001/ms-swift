"""All six grouped GEMMs of one MoE expert layer with DeepGEMM (MUSA port) in the contiguous
layout: timing, host blocking, and numerics against a per-expert reference.

Why the contiguous layout and not the faster masked one: masked only comes in the "nt" form
(weights [out, in]), which covers the forward but not dgrad; doing dgrad there needs a
transposed copy of every weight (300 MB per layer). The contiguous layout supports
  forward  m_grouped_bf16_gemm_nt_contiguous   X [M,kin] x W [G,nout,kin] -> [M,nout]
  dgrad    m_grouped_bf16_gemm_nn_contiguous   dY [M,nout] x W [G,nout,kin] -> [M,kin]
  wgrad    k_grouped_bf16_gemm_tn_contiguous   dY^T x X per expert -> [G,nout,kin]
all three taking the group of each row from a device tensor, rows marked -1 being padding.

Per rank per layer with EP4: 4 sequences of 8192 tokens, top-8 -> 65536 (token, expert) rows
over 32 local experts; fc1 2048 -> 1536 (gated), fc2 768 -> 2048. Alignment 128 per expert.
"""
import statistics
import time

import torch
import torch_musa  # noqa: F401
import deep_gemm

torch.manual_seed(0)
dev = torch.device("musa:0")
G, ROWS, K1, N1, K2, N2 = 32, 65536, 2048, 1536, 768, 2048
ALIGN = deep_gemm.get_mk_alignment_for_contiguous_layout()
ITERS = 20


def group_sizes(skew):
    if not skew:
        return [ROWS // G] * G
    hot = int(7.6 * ROWS / G)
    rest = (ROWS - hot) // (G - 1)
    out = [rest] * G
    out[0] = hot
    out[-1] += ROWS - sum(out)
    return out


def timed(name, call):
    for _ in range(3):
        call()
    torch.musa.synchronize()
    ts = []
    for _ in range(ITERS):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); call(); e1.record()
        torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1))
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        call()
    cpu = (time.perf_counter() - t0) / ITERS * 1e3
    torch.musa.synchronize()
    ms = statistics.median(ts)
    print(f"  {name:58s} {ms:6.2f} ms   cpu-per-call {cpu:5.2f} ms", flush=True)
    return ms


def rel_err(x, ref):
    return ((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()


for skew in (False, True):
    ms = group_sizes(skew)
    padded = [(m + ALIGN - 1) // ALIGN * ALIGN for m in ms]
    m_sum = sum(padded)
    idx = torch.full((m_sum,), -1, dtype=torch.int32, device=dev)
    off = 0
    for g, (m, p) in enumerate(zip(ms, padded)):
        idx[off:off + m] = g
        off += p
    x1 = torch.randn(m_sum, K1, device=dev, dtype=torch.bfloat16)
    x2 = torch.randn(m_sum, K2, device=dev, dtype=torch.bfloat16)
    w1 = (torch.randn(G, N1, K1, device=dev) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(G, N2, K2, device=dev) * 0.02).to(torch.bfloat16)
    counts = torch.tensor(ms, dtype=torch.int32, device=dev)      # per-expert valid lengths, on device
    g1 = torch.randn(m_sum, N1, device=dev, dtype=torch.bfloat16)
    g2 = torch.randn(m_sum, N2, device=dev, dtype=torch.bfloat16)
    d1 = torch.empty(m_sum, N1, device=dev, dtype=torch.bfloat16)
    d2 = torch.empty(m_sum, N2, device=dev, dtype=torch.bfloat16)
    dx1 = torch.empty(m_sum, K1, device=dev, dtype=torch.bfloat16)
    dx2 = torch.empty(m_sum, K2, device=dev, dtype=torch.bfloat16)
    dw1 = torch.empty(G, N1, K1, device=dev, dtype=torch.bfloat16)
    dw2 = torch.empty(G, N2, K2, device=dev, dtype=torch.bfloat16)

    def dg(g, w, out):
        # dgrad has no "nn" bf16 kernel here, so feed the transposed weight to the "nt" one.
        # The copy is made inside the backward (not kept resident): ~0.25 ms for both weights.
        return deep_gemm.m_grouped_bf16_gemm_nt_contiguous(g, w.transpose(1, 2).contiguous(), out, idx)

    def wg(g, x, out):
        # k-grouped: dW[g] = dY_g^T @ X_g over each expert's valid rows, lengths read from device
        return deep_gemm.k_grouped_bf16_gemm_tn_contiguous(g, x, out, None, counts)

    print(f"=== {'skewed (hot expert 7.6x)' if skew else 'balanced'}: valid rows {sum(ms)}, padded {m_sum}, alignment {ALIGN}", flush=True)
    fwd1 = lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(x1, w1, d1, idx)
    fwd2 = lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(x2, w2, d2, idx)
    dg2 = lambda: dg(g2, w2, dx2)
    dg1 = lambda: dg(g1, w1, dx1)
    wg1 = lambda: wg(g1, x1, dw1)
    wg2 = lambda: wg(g2, x2, dw2)
    t = 0.0
    for name, call in (("fwd  fc1  X[M,2048] x W1[G,1536,2048]  (nt)", fwd1),
                       ("fwd  fc2  X[M, 768] x W2[G,2048, 768]  (nt)", fwd2),
                       ("dgrad fc2 dY2[M,2048] x W2^T          (nt + transpose copy)", dg2),
                       ("dgrad fc1 dY1[M,1536] x W1^T          (nt + transpose copy)", dg1),
                       ("wgrad fc1 dY1^T x X1 -> dW1[G,1536,2048] (k-grouped, counts on device)", wg1),
                       ("wgrad fc2 dY2^T x X2 -> dW2[G,2048, 768] (k-grouped, counts on device)", wg2)):
        try:
            t += timed(name, call)
        except Exception as exc:  # report and go on: one unsupported GEMM is a finding too
            print(f"  {name:58s} FAILED: {repr(exc)[:200]}", flush=True)
    print(f"  six GEMMs of one layer (fwd+bwd): {t:.2f} ms   (TE grouped GEMM at 264 TFLOP/s: "
          f"{3 * 2 * sum(ms) * (K1 * N1 + K2 * N2) / 264e12 * 1e3:.2f} ms)", flush=True)

    # numerics on the valid rows of every expert, with garbage planted in the padding rows:
    # a k-grouped or nn kernel that read -1 rows would show it here
    pad = idx == -1
    for buf in (x1, x2, g1, g2):
        buf[pad] = 777.0
    fwd1(); fwd2(); dg2(); dg1(); wg1(); wg2()
    torch.musa.synchronize()
    e = {"fwd1": 0.0, "fwd2": 0.0, "dgrad2": 0.0, "dgrad1": 0.0, "wgrad1": 0.0, "wgrad2": 0.0}
    off = 0
    for g, (m, p) in enumerate(zip(ms, padded)):
        sl = slice(off, off + m)
        e["fwd1"] = max(e["fwd1"], rel_err(d1[sl], x1[sl] @ w1[g].t()))
        e["fwd2"] = max(e["fwd2"], rel_err(d2[sl], x2[sl] @ w2[g].t()))
        e["dgrad2"] = max(e["dgrad2"], rel_err(dx2[sl], g2[sl] @ w2[g]))
        e["dgrad1"] = max(e["dgrad1"], rel_err(dx1[sl], g1[sl] @ w1[g]))
        e["wgrad1"] = max(e["wgrad1"], rel_err(dw1[g], g1[sl].t() @ x1[sl]))
        e["wgrad2"] = max(e["wgrad2"], rel_err(dw2[g], g2[sl].t() @ x2[sl]))
        off += p
    print("  rel err vs per-expert reference (garbage in padding rows): " +
          " ".join(f"{k} {v:.1e}" for k, v in e.items()), flush=True)

    if skew:
        # The wgrad above is wrong once groups need alignment gaps. Hypothesis: k-grouped cuts
        # the rows at the running sum of `counts` and assumes no gaps, so the aligned gaps
        # (garbage above) land inside a group. Pass the aligned lengths instead and keep the
        # gap rows at zero; also look at what the forward/dgrad kernels leave in gap rows.
        aligned = torch.tensor(padded, dtype=torch.int32, device=dev)
        x1[pad] = 0; x2[pad] = 0; g1[pad] = 0; g2[pad] = 0
        dw1.zero_(); dw2.zero_()
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(g1, x1, dw1, None, aligned)
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(g2, x2, dw2, None, aligned)
        d1.zero_(); d2.zero_(); dx1.zero_(); dx2.zero_()
        fwd1(); fwd2(); dg2(); dg1()
        torch.musa.synchronize()
        e_a1 = e_a2 = 0.0
        off = 0
        for g, (m, p) in enumerate(zip(ms, padded)):
            sl = slice(off, off + m)
            e_a1 = max(e_a1, rel_err(dw1[g], g1[sl].t() @ x1[sl]))
            e_a2 = max(e_a2, rel_err(dw2[g], g2[sl].t() @ x2[sl]))
            off += p
        print(f"  wgrad with ALIGNED counts and zeroed gap rows: wgrad1 {e_a1:.1e} wgrad2 {e_a2:.1e}", flush=True)
        print(f"  what the kernels write into gap rows (outputs were zeroed first): "
              f"fwd1 {d1[pad].abs().max().item():.3g} fwd2 {d2[pad].abs().max().item():.3g} "
              f"dgrad2 {dx2[pad].abs().max().item():.3g} dgrad1 {dx1[pad].abs().max().item():.3g}", flush=True)
        # bincount sizes its output from the max value -> a device-to-host sync; count with a
        # fixed-size scatter_add instead
        expert_ids = torch.randint(0, G, (ROWS,), device=dev)
        ones = torch.ones(ROWS, device=dev, dtype=torch.int32)
        cnt = lambda: torch.zeros(G, dtype=torch.int32, device=dev).scatter_add_(0, expert_ids, ones)
        timed("counts: zeros(G).scatter_add_ (fixed size, no sync)", cnt)
        torch.musa.synchronize()
        t0 = time.perf_counter(); cnt(); cpu = (time.perf_counter() - t0) * 1e3; torch.musa.synchronize()
        print(f"    first-call host time {cpu:.2f} ms (bincount for comparison below)", flush=True)
        try:
            timed("counts: torch.bincount (sizes output from max -> syncs?)", lambda: torch.bincount(expert_ids, minlength=G))
            torch.musa.synchronize()
            t0 = time.perf_counter(); torch.bincount(expert_ids, minlength=G); cpu = (time.perf_counter() - t0) * 1e3; torch.musa.synchronize()
            print(f"    first-call host time {cpu:.2f} ms", flush=True)
        except Exception as exc:
            print("    bincount failed:", repr(exc)[:120], flush=True)

# device-side permutation cost (rows = (token, expert) pairs)
T = 32768
hidden = torch.randn(T, K1, device=dev, dtype=torch.bfloat16)
tok = torch.randint(0, T, (ROWS,), device=dev)
m_max = ROWS + G * ALIGN
pos = torch.randperm(m_max, device=dev)[:ROWS].to(torch.int64)
buf = torch.empty(m_max, K1, device=dev, dtype=torch.bfloat16)
print("=== device-side permutation", flush=True)
timed("scatter: buf.index_copy_(0, pos, hidden.index_select(0, tok))",
      lambda: buf.index_copy_(0, pos, hidden.index_select(0, tok)))
timed("gather:  buf.index_select(0, pos)", lambda: buf.index_select(0, pos))
expert = torch.randint(0, G, (ROWS,), device=dev, dtype=torch.int32)
timed("sort 65536 expert ids (torch.sort, stable)", lambda: torch.sort(expert, stable=True))
counts = torch.bincount(expert, minlength=G)
timed("bincount + cumsum (offsets per expert)", lambda: torch.cumsum(torch.bincount(expert, minlength=G), 0))
