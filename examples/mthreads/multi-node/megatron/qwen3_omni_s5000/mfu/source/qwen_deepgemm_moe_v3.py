"""A MoE expert layer with no host synchronisation: DeepGEMM grouped GEMMs plus six small Triton
kernels for everything around them. Single GPU, no Megatron, with a per-expert reference check:

    python3 qwen_deepgemm_moe_v3.py

Why this file exists: qwen_deepgemm_moe_proto.py showed the layout works and is exact but
spent ~18 ms per layer outside the GEMMs (index_add_ atomics, gathers over all 262k candidates,
unfused SwiGLU backward, weight stacks). Those pieces are fused here; the per-op numbers are
printed so the remaining overhead is explicit.

Layout (all fixed shapes, nothing sized from the device): candidates are the [T, topk] (token,
expert) pairs in token-major order; a stable argsort by local expert puts this rank's pairs first
in 128-aligned blocks (DeepGEMM's contiguous layout, gap rows marked -1 in m_indices) and the
other ranks' pairs last. The permutation is a gather in destination order through a small index
table (row_src), so gap rows are zero by construction -- which the k-grouped weight gradient
needs together with the 128-aligned lengths.

Shapes follow the run: T = 32768 gathered tokens (4 ranks x 8192), topk 8 of 128 experts, 32
local experts, hidden 2048, ffn 768 (fc1 out 1536, first half gated as in TEGroupedMLP).

Known defect, kept only as the timing reference: the unpermute kernel reads the probabilities as
data, so no gradient reaches the router. qwen_deepgemm_moe.py, the integrated version, multiplies
them on the activation instead and passes the gradient check with probabilities that require grad.
"""
import statistics
import time

import torch
import torch_musa  # noqa: F401
import torch.nn.functional as F
import triton
import triton.language as tl
import deep_gemm

torch.manual_seed(0)
dev = torch.device("musa:0")
bf16 = torch.bfloat16
T, TOPK, E_TOTAL, G, H, FFN = 32768, 8, 128, 32, 2048, 768
N1 = 2 * FFN
ALIGN = deep_gemm.get_mk_alignment_for_contiguous_layout()
M_CAP = (T * TOPK // (E_TOTAL // G)) * 5 // 4       # mean local rows x 1.25; rank imbalance measured 1.16
N_CAND = T * TOPK
_STATIC = {}


# ----------------------------------------------------------------------------- Triton kernels
@triton.jit
def _gather_rows(src_ptr, tok_ptr, hid_ptr, w_ptr, out_ptr, H: tl.constexpr, BLOCK: tl.constexpr, WEIGHTED: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(src_ptr + r)
    ok = s >= 0
    s0 = tl.where(ok, s, 0)
    x = tl.load(hid_ptr + tl.load(tok_ptr + s0) * H + cols, mask=ok, other=0.0)
    if WEIGHTED:
        x = x * tl.load(w_ptr + s0)
    tl.store(out_ptr + r * H + cols, x)


@triton.jit
def _token_sum(pos_ptr, w_ptr, y_ptr, out_ptr, TOPK: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        j = t * TOPK + k
        w = tl.load(w_ptr + j).to(tl.float32)
        pos = tl.load(pos_ptr + j)
        v = tl.load(y_ptr + pos * H + cols, mask=w != 0.0, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


@triton.jit
def _swiglu_fwd(h_ptr, act_ptr, N1: tl.constexpr, F: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(h_ptr + r * N1 + cols).to(tl.float32)
    u = tl.load(h_ptr + r * N1 + F + cols).to(tl.float32)
    tl.store(act_ptr + r * F + cols, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16))


@triton.jit
def _swiglu_bwd(h_ptr, dact_ptr, dh_ptr, N1: tl.constexpr, F: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(h_ptr + r * N1 + cols).to(tl.float32)
    u = tl.load(h_ptr + r * N1 + F + cols).to(tl.float32)
    d = tl.load(dact_ptr + r * F + cols).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    sg = g * sig
    tl.store(dh_ptr + r * N1 + cols, (d * u * (sig + sg * (1.0 - sig))).to(tl.bfloat16))
    tl.store(dh_ptr + r * N1 + F + cols, (d * sg).to(tl.bfloat16))


# ----------------------------------------------------------------------------- layout
def build_layout(routing_map):
    """Everything on device, fixed shapes, no host reads. routing_map: [T, E_TOTAL], exactly TOPK ones per row."""
    if "tok" not in _STATIC:
        _STATIC["tok"] = (torch.arange(N_CAND, device=dev) // TOPK).to(torch.int32)
        _STATIC["arange"] = torch.arange(N_CAND, device=dev)
    ids = routing_map.to(torch.int32).topk(TOPK, dim=1).indices                 # topk has no uint8 on MUSA
    key_flat = torch.where(ids < G, ids, G).to(torch.int64).reshape(-1)
    order = torch.argsort(key_flat, stable=True)
    key_sorted = key_flat[order]
    # Counts from the sorted keys by binary search, no histogram: scatter_add_ serialises on MUSA
    # when many elements hit one address -- 6.2 s over the sorted keys, and still 4.4 s over the
    # unsorted ones because three quarters of the candidates carry the sentinel key.
    bounds = torch.searchsorted(key_sorted, torch.arange(G + 2, device=dev))    # first index >= g, g = 0..G+1
    counts = (bounds[1:] - bounds[:-1]).contiguous()
    aligned = (counts + (ALIGN - 1)) // ALIGN * ALIGN
    offs_aligned = torch.cumsum(aligned, 0) - aligned
    pos_all = offs_aligned[key_sorted] + _STATIC["arange"] - (torch.cumsum(counts, 0) - counts)[key_sorted]
    valid = key_sorted < G
    # The other ranks' pairs are the tail of the sorted order. They must not touch the data rows, so
    # each goes to its own scratch cell after them (index tables only, a few MB): `rank` is their
    # position within that tail, hence distinct. One shared scratch cell would be 196k duplicate
    # destinations for index_copy_, which takes a serialising path on MUSA (6.3 s, measured).
    pos_scratch = torch.where(valid, pos_all, M_CAP + (_STATIC["arange"] - (torch.cumsum(counts, 0) - counts)[key_sorted]))
    row_src = torch.full((M_CAP + N_CAND,), -1, dtype=torch.int32, device=dev)
    row_src.index_copy_(0, pos_scratch, order.to(torch.int32))                  # per data row: candidate index
    m_idx = torch.full((M_CAP + N_CAND,), -1, dtype=torch.int32, device=dev)
    m_idx.index_copy_(0, pos_scratch, key_sorted.to(torch.int32))
    pos_cand = torch.empty(N_CAND, dtype=torch.int64, device=dev)
    pos_cand.index_copy_(0, order, torch.where(valid, pos_all, torch.full_like(pos_all, M_CAP - 1)))
    return {
        "row_src": row_src[:M_CAP], "m_indices": m_idx[:M_CAP],
        "pos_cand": pos_cand.to(torch.int32), "valid": (key_flat < G).to(bf16),   # 0/1 as bf16: the weight of _token_sum
        "aligned": aligned[:G].to(torch.int32).contiguous(), "ids": ids,
    }


# ----------------------------------------------------------------------------- autograd pieces
def _grid(rows, cols, block):
    return (rows, cols // block)


class Permute(torch.autograd.Function):
    """x_pad[r] = hidden[token of candidate row_src[r]], zero at gap rows."""

    @staticmethod
    def forward(ctx, hidden, L):
        ctx.L = L
        x_pad = torch.empty(M_CAP, H, device=dev, dtype=bf16)
        _gather_rows[_grid(M_CAP, H, 1024)](L["row_src"], _STATIC["tok"], hidden, hidden, x_pad, H, 1024, False)
        return x_pad

    @staticmethod
    def backward(ctx, g):
        gh = torch.empty(T, H, device=dev, dtype=bf16)
        _token_sum[_grid(T, H, 1024)](ctx.L["pos_cand"], ctx.L["valid"], g, gh, TOPK, H, 1024)
        return gh, None


class Unpermute(torch.autograd.Function):
    """out[t] = sum_k p[t, k] * y[pos[t, k, :]] over this rank's candidates."""

    @staticmethod
    def forward(ctx, y, p_cand, L):
        ctx.save_for_backward(p_cand)
        ctx.L = L
        out = torch.empty(T, H, device=dev, dtype=bf16)
        _token_sum[_grid(T, H, 1024)](L["pos_cand"], p_cand, y, out, TOPK, H, 1024)
        return out

    @staticmethod
    def backward(ctx, g):
        (p_cand,) = ctx.saved_tensors
        gy = torch.empty(M_CAP, H, device=dev, dtype=bf16)
        _gather_rows[_grid(M_CAP, H, 1024)](ctx.L["row_src"], _STATIC["tok"], g, p_cand, gy, H, 1024, True)
        # p_cand = where(valid, prob, 0) is linear in prob: d prob = sum over the row of g * y[pos]
        return gy, None, None


class SwiGLU(torch.autograd.Function):
    """act = silu(h[:, :F]) * h[:, F:], first half gated as in TEGroupedMLP."""

    @staticmethod
    def forward(ctx, h):
        ctx.save_for_backward(h)
        act = torch.empty(M_CAP, FFN, device=dev, dtype=bf16)
        _swiglu_fwd[_grid(M_CAP, FFN, 256)](h, act, N1, FFN, 256)
        return act

    @staticmethod
    def backward(ctx, dact):
        (h,) = ctx.saved_tensors
        dh = torch.empty(M_CAP, N1, device=dev, dtype=bf16)
        _swiglu_bwd[_grid(M_CAP, FFN, 256)](h, dact, dh, N1, FFN, 256)
        return dh


class GroupedGEMM(torch.autograd.Function):
    """out = a @ W[g]^T per row group. dA = g @ W (nt with the transposed weight), dW[g] = g^T @ a."""

    @staticmethod
    def forward(ctx, a, w_stack, m_idx, aligned_counts, w_source):
        ctx.save_for_backward(a)
        ctx.w_source, ctx.m_idx, ctx.aligned_counts = w_source, m_idx, aligned_counts
        out = torch.empty(a.shape[0], w_stack.shape[1], device=dev, dtype=bf16)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, w_stack, out, m_idx)
        return out

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        w = torch.stack([p.detach() for p in ctx.w_source])                      # rebuilt, never saved across micro-batches
        da = torch.empty(a.shape[0], w.shape[2], device=dev, dtype=bf16)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(g, w.transpose(1, 2).contiguous(), da, ctx.m_idx)
        dw = torch.empty(w.shape[0], w.shape[1], w.shape[2], device=dev, dtype=bf16)
        deep_gemm.k_grouped_bf16_gemm_tn_contiguous(g, a, dw, None, ctx.aligned_counts)
        return da, dw, None, None, None                                          # StackBackward splits dw per expert


def moe_layer(hidden, probs, routing_map, weights1, weights2, build=True, L=None):
    """hidden [T, H], probs [T, E_TOTAL], routing_map [T, E_TOTAL]. build=False reuses a layout."""
    if build or L is None:
        L = build_layout(routing_map)
    p_cand = torch.where(L["valid"] > 0, probs.gather(1, L["ids"]).reshape(-1), torch.zeros(1, dtype=bf16, device=dev))
    x_pad = Permute.apply(hidden, L)
    h = GroupedGEMM.apply(x_pad, torch.stack(list(weights1)), L["m_indices"], L["aligned"], list(weights1))   # [M_CAP, N1]
    act = SwiGLU.apply(h)                                                                        # [M_CAP, FFN]
    y = GroupedGEMM.apply(act, torch.stack(list(weights2)), L["m_indices"], L["aligned"], list(weights2))    # [M_CAP, H]
    return Unpermute.apply(y, p_cand, L)


def reference(hidden, probs, routing_map, weights1, weights2):
    """Plain per-expert computation in fp32: the number to match."""
    out = torch.zeros(T, H, device=dev, dtype=torch.float32)
    for e in range(G):
        tok = routing_map[:, e].nonzero().squeeze(1)
        if tok.numel() == 0:
            continue
        x = hidden[tok].float() @ weights1[e].float().t()
        act = F.silu(x[:, :FFN]) * x[:, FFN:]
        out.index_add_(0, tok, (act @ weights2[e].float().t()) * probs[tok, e, None].float())
    return out


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def skew_map(hot):
    logits = torch.randn(T, E_TOTAL, device=dev)
    if hot:
        logits[::3, 0] += 6.0                     # a third of the tokens pulled onto local expert 0, inside the capacity
    idx = logits.topk(TOPK, dim=1).indices
    rm = torch.zeros(T, E_TOTAL, dtype=torch.bool, device=dev).scatter_(1, idx, True)
    p = torch.where(rm, torch.softmax(logits.float(), -1), torch.zeros(T, E_TOTAL, device=dev))
    return rm, p.to(bf16)


def timed_call(fn, iters=15):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        e0.record(); fn(); e1.record()
        torch.musa.synchronize()
        ts.append(e0.elapsed_time(e1))
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    cpu = (time.perf_counter() - t0) / iters * 1e3
    torch.musa.synchronize()
    return statistics.median(ts), cpu


w1 = [(torch.randn(N1, H, device=dev) * 0.02).to(bf16).requires_grad_() for _ in range(G)]
w2 = [(torch.randn(H, FFN, device=dev) * 0.02).to(bf16).requires_grad_() for _ in range(G)]
for hot in (False, True):
    rm, p = skew_map(hot)
    hidden = (torch.randn(T, H, device=dev) * 0.5).to(bf16).requires_grad_()
    gout = torch.randn(T, H, device=dev).to(bf16)
    L = build_layout(rm)
    pairs = int(rm[:, :G].sum().item())
    print(f"=== {'hot local expert' if hot else 'balanced'}: local pairs {pairs} (capacity {M_CAP}), "
          f"aligned rows {int(L['aligned'].sum().item())}, hottest {int(rm[:, :G].sum(0).max().item())} rows", flush=True)

    out = moe_layer(hidden, p, rm, w1, w2, L=L)
    out.backward(gout)
    grads_new = [hidden.grad.clone()] + [w.grad.clone() for w in w1] + [w.grad.clone() for w in w2]
    hidden.grad = None
    for w in w1 + w2:
        w.grad = None
    hidden_f = hidden.detach().float().requires_grad_()
    w1_f = [w.detach().float().requires_grad_() for w in w1]
    w2_f = [w.detach().float().requires_grad_() for w in w2]
    ref = reference(hidden_f, p, rm, w1_f, w2_f)
    ref.backward(gout.float())
    e = [rel(a, b) for a, b in zip(grads_new, [hidden_f.grad] + [w.grad for w in w1_f] + [w.grad for w in w2_f])]
    print(f"  output rel err {rel(out, ref):.2e} | grad rel err: input {e[0]:.2e}, fc1 max {max(e[1:1 + G]):.2e}, "
          f"fc2 max {max(e[1 + G:]):.2e}", flush=True)
    for w in w1 + w2:
        w.grad = None

    # the real cost: routing changes every layer and micro-batch, so the layout is rebuilt every call
    def once():
        h = hidden.detach().requires_grad_()
        moe_layer(h, p, rm, w1, w2, build=True).backward(gout)
    gpu_ms, cpu_ms = timed_call(once)
    print(f"  whole layer fwd+bwd incl. layout: {gpu_ms:.2f} ms gpu, {cpu_ms:.2f} ms host", flush=True)

    def fwd_only():
        with torch.no_grad():
            moe_layer(hidden.detach(), p, rm, [w.detach() for w in w1], [w.detach() for w in w2], build=True)
    print(f"    forward only (incl. layout, weight stacks): {timed_call(fwd_only)[0]:.2f} ms", flush=True)
    print(f"    layout build alone: {timed_call(lambda: build_layout(rm))[0]:.2f} ms", flush=True)
    x_pad = Permute.apply(hidden.detach().requires_grad_(), L)
    w1s = torch.stack([w.detach() for w in w1]); w2s = torch.stack([w.detach() for w in w2])
    h1 = GroupedGEMM.apply(x_pad, w1s, L["m_indices"], L["aligned"], [w.detach() for w in w1])
    act = SwiGLU.apply(h1)
    g_h = torch.randn(M_CAP, N1, device=dev).to(bf16)
    print(f"    fc1 fwd {timed_call(lambda: GroupedGEMM.apply(x_pad, w1s, L['m_indices'], L['aligned'], [w.detach() for w in w1]))[0]:.2f}"
          f" | fc2 fwd {timed_call(lambda: GroupedGEMM.apply(act, w2s, L['m_indices'], L['aligned'], [w.detach() for w in w2]))[0]:.2f}"
          f" | swiglu fwd {timed_call(lambda: SwiGLU.apply(h1))[0]:.2f}"
          f" | swiglu bwd {timed_call(lambda: _swiglu_bwd[_grid(M_CAP, FFN, 256)](h1, act, torch.empty(M_CAP, N1, device=dev, dtype=bf16), N1, FFN, 256))[0]:.2f} ms",
          flush=True)
    def fc1_full():
        GroupedGEMM.apply(x_pad, w1s, L["m_indices"], L["aligned"], [w.detach() for w in w1]).backward(g_h)
    print(f"    fc1 fwd+bwd (one GroupedGEMM call incl. backward stacks and transposes) {timed_call(fc1_full)[0]:.2f} ms", flush=True)
    for w in w1 + w2:
        w.grad = None
