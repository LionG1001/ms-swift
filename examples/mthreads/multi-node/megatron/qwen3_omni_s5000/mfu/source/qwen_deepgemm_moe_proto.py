"""Prototype of a host-synchronisation-free MoE expert layer on DeepGEMM (MUSA port), with a
per-expert reference check and a piece-by-piece timing. Single GPU, no Megatron:

    python3 qwen_deepgemm_moe_proto.py

Why: TE's grouped GEMM needs the per-expert token counts on the host, and getting them there is
the counts.cpu() in dispatch_postprocess -- two per MoE layer per micro-batch, the largest wall
on the two-node and four-node runs. deep_gemm in this image takes the group of each row from a
device tensor for all three GEMMs of an expert layer (measured 7.12 ms per layer against TE's
7.03 ms, launch cost <= 0.03 ms of host time).

The hard part is the layout. Without a host count nothing can be sized exactly and nonzero()
is a synchronisation, so everything is built for a fixed upper bound of rows:
  candidates   every (token, k) pair of the router: [T, topk]
  key          local expert id for pairs on this rank, G (a sentinel) for the others
  order        argsort(key) -> local pairs first, sorted by expert, sentinels last
  pos          destination row of each candidate in the 128-aligned contiguous layout;
               sentinels point at an index scratch pad, never at the data
  row_src      per data row (upper bound M_CAP rows): the candidate that lands there, else -1
  x_pad        where(row_src >= 0, hidden[token_of_candidate], 0)     -- gap rows are zero
DeepGEMM writes zero into rows marked -1 and skips them on read, so gaps stay zero all the way
through the activation; the weight gradient is taken over the 128-aligned blocks (zero rows add
nothing). The permutation is a gather in destination order, which is also what autograd wants.

Shapes follow the run: T = 32768 gathered tokens (4 ranks x 8192), topk 8 of 128 experts, 32
local experts, hidden 2048, ffn 768 (fc1 out 1536, first half gated as in TEGroupedMLP: glu).
"""
import statistics
import time

import torch
import torch_musa  # noqa: F401
import torch.nn.functional as F
import deep_gemm

torch.manual_seed(0)
dev = torch.device("musa:0")
bf16 = torch.bfloat16
T, TOPK, E_TOTAL, G, H, FFN = 32768, 8, 128, 32, 2048, 768
ALIGN = deep_gemm.get_mk_alignment_for_contiguous_layout()
M_CAP = (T * TOPK // (E_TOTAL // G)) * 5 // 4      # mean local rows x 1.25 (rank imbalance measured 1.16)
N1 = 2 * FFN


def build_layout(routing_map):
    """All on device, fixed shapes. routing_map: [T, E_TOTAL] with exactly TOPK ones per row."""
    ids = routing_map.to(torch.int32).topk(TOPK, dim=1).indices                 # [T, topk]; topk has no uint8 on MUSA
    key = torch.where(ids < G, ids.to(torch.int64), torch.full_like(ids, G, dtype=torch.int64))
    key_flat = key.reshape(-1)                                                   # [T*topk]
    order = torch.argsort(key_flat, stable=True)
    key_sorted = key_flat[order]
    counts = torch.zeros(G + 1, dtype=torch.int64, device=dev).scatter_add_(     # no bincount: it synchronises
        0, key_sorted, torch.ones_like(key_sorted))
    aligned = (counts + (ALIGN - 1)) // ALIGN * ALIGN
    offs_aligned = torch.cumsum(aligned, 0) - aligned                            # first row of each expert's block
    start_sorted = torch.cumsum(counts, 0) - counts                              # first position of each group in `order`
    rank = torch.arange(order.numel(), device=dev, dtype=torch.int64) - start_sorted[key_sorted]
    pos_all = offs_aligned[key_sorted] + rank
    n_cand = order.numel()
    valid = key_sorted < G
    pos = torch.where(valid, pos_all, torch.full_like(pos_all, M_CAP))           # sentinels -> scratch pad after the data
    row_src = torch.full((M_CAP + n_cand,), -1, dtype=torch.int64, device=dev)
    row_src.index_copy_(0, pos, order)                                            # per destination row: candidate index
    m_indices = torch.full((M_CAP,), -1, dtype=torch.int32, device=dev)
    m_indices.index_copy_(0, pos_all[valid], key_sorted[valid].to(torch.int32))
    # For reads back out of a data buffer of M_CAP rows, a sentinel candidate points at the last
    # row (any in-range index); its probability is zero, so whatever is read there is dropped.
    pos_in = torch.where(valid, pos_all, torch.full_like(pos_all, M_CAP - 1))
    # candidate-order views (token-major): destination row of each candidate and whether it is on this rank
    pos_cand = torch.empty(n_cand, dtype=torch.int64, device=dev)
    pos_cand.index_copy_(0, order, pos_in)
    valid_cand = key_flat < G
    return {
        "order": order, "key": key_flat, "cand_tok": order // TOPK, "pos": pos_in, "ids": ids,
        "row_src": row_src[:M_CAP], "src": row_src[:M_CAP].clamp_min(0),
        "pos_cand": pos_cand, "valid_cand": valid_cand,
        "m_indices": m_indices, "aligned": aligned[:G].to(torch.int32).contiguous(),
    }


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
        # grads for (a, w_stack, m_idx, aligned_counts, w_source); StackBackward splits dw onto the experts
        return da, dw, None, None, None


def experts_forward(x_pad, m_indices, aligned, weights1, weights2, tick=None):
    """Explicit ops so autograd handles activation and index math; GEMMs through GroupedGEMM."""
    w1s = torch.stack(list(weights1))            # differentiable stack, rebuilt every call (0.4 ms, nothing resident)
    w2s = torch.stack(list(weights2))
    h = GroupedGEMM.apply(x_pad, w1s, m_indices, aligned, list(weights1))        # [M_CAP, N1]
    if tick:
        tick()
    gate, up = h.chunk(2, dim=-1)
    act = F.silu(gate) * up                                                                 # [M_CAP, FFN]
    if tick:
        tick()
    y = GroupedGEMM.apply(act, w2s, m_indices, aligned, list(weights2))         # [M_CAP, H]
    if tick:
        tick()
    return y


def candidate_probs(probs, L):
    """Probability of each candidate pair in sorted order; zero for pairs that are not on this rank."""
    p = probs.gather(1, L["ids"]).reshape(-1)[L["order"]]
    return torch.where((L["key"][L["order"]] < G), p, torch.zeros_like(p))


class GatherRows(torch.autograd.Function):
    """x_pad = hidden[token of the candidate at each data row], zero at gap rows.

    A gather in destination order (no scatter, no atomics). Backward: each token's gradient is
    the sum over its TOPK candidates, which is a plain sum over a [T, TOPK, H] view because the
    candidates are in token-major order."""

    @staticmethod
    def forward(ctx, hidden, row_src, src_cand, pos_cand, valid_cand):
        ctx.save_for_backward(row_src, src_cand, pos_cand, valid_cand)
        tok = torch.arange(valid_cand.numel(), device=hidden.device) // TOPK
        rows = hidden.index_select(0, tok[src_cand])
        return torch.where((row_src >= 0)[:, None], rows, torch.zeros((), dtype=hidden.dtype, device=hidden.device))

    @staticmethod
    def backward(ctx, g):
        row_src, src_cand, pos_cand, valid_cand = ctx.saved_tensors
        # candidate order first: grad of each candidate row, zero where it is not on this rank
        gc = g.index_select(0, pos_cand) * valid_cand[:, None]
        gh = gc.view(-1, TOPK, g.shape[1]).sum(1)
        return gh, None, None, None, None


class UnpermuteRows(torch.autograd.Function):
    """out[token] = sum_k y[pos(candidate t,k)] * p(candidate t,k), in candidate (token-major) order.
    Backward: grad wrt y in destination order, through the same row_src trick as the forward gather."""

    @staticmethod
    def forward(ctx, y, pos_cand, p_cand, row_src, src_cand):
        ctx.save_for_backward(pos_cand, p_cand, row_src, src_cand)
        v = y.index_select(0, pos_cand) * p_cand[:, None]           # [T*TOPK, H]
        return v.view(-1, TOPK, y.shape[1]).sum(1)

    @staticmethod
    def backward(ctx, g):
        pos_cand, p_cand, row_src, src_cand = ctx.saved_tensors
        T = g.shape[0]
        tok = torch.arange(p_cand.numel(), device=g.device) // TOPK
        gv = g.index_select(0, tok) * p_cand[:, None]                # grad wrt each candidate row
        gy = gv.index_select(0, src_cand)
        return torch.where((row_src >= 0)[:, None], gy, torch.zeros((), dtype=g.dtype, device=g.device)), None, None, None, None


def moe_layer(hidden, probs, routing_map, weights1, weights2, L, tick=None):
    """hidden [T, H], probs [T, E_TOTAL], routing_map [T, E_TOTAL]."""
    p_cand = torch.where(L["valid_cand"], probs.gather(1, L["ids"]).reshape(-1),
                         torch.zeros(1, dtype=probs.dtype, device=dev))     # per candidate, zero off-rank
    L["p_cand"] = p_cand
    x_pad = GatherRows.apply(hidden, L["row_src"], L["src"], L["pos_cand"], L["valid_cand"])
    if tick:
        tick()
    y = experts_forward(x_pad, L["m_indices"], L["aligned"], weights1, weights2, tick)
    out = UnpermuteRows.apply(y, L["pos_cand"], p_cand, L["row_src"], L["src"])
    if tick:
        tick()
    return out


def moe_layer_v1(hidden, probs, routing_map, weights1, weights2, L, tick=None):
    """First version, kept for the timing comparison: index_add_ (atomics) in the unpermute and
    autograd's index_add_ backward for the index ops."""
    src = L["row_src"].clamp_min(0)
    tok = torch.arange(L["ids"].numel(), device=dev) // TOPK                      # token of each candidate
    rows = hidden.index_select(0, tok[src])                                        # [M_CAP, H]
    x_pad = torch.where((L["row_src"] >= 0)[:, None], rows, torch.zeros(1, dtype=bf16, device=dev))
    if tick:
        tick()
    y = experts_forward(x_pad, L["m_indices"], L["aligned"], weights1, weights2, tick)
    p = candidate_probs(probs, L)
    y_rows = y.index_select(0, L["pos"][:M_CAP]) * p[:M_CAP, None]                 # probs on the expert output, as TEGroupedMLP does
    out = torch.zeros(T, H, device=dev, dtype=torch.float32)
    out.index_add_(0, L["cand_tok"][:M_CAP], y_rows.float())
    if tick:
        tick()
    return out.to(bf16)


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
    """Routing with every token's first choice forced onto one local expert (hot) or not."""
    logits = torch.randn(T, E_TOTAL, device=dev)
    if hot:
        logits[::3, 0] += 6.0                   # a third of the tokens pulled onto local expert 0, inside the capacity
    idx = logits.topk(TOPK, dim=1).indices
    rm = torch.zeros(T, E_TOTAL, dtype=torch.bool, device=dev).scatter_(1, idx, True)
    p = torch.where(rm, torch.softmax(logits.float(), -1), torch.zeros(T, E_TOTAL, device=dev))
    return rm, p.to(bf16)


def timed_call(fn, iters=10):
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
    L = build_layout(rm)
    local_pairs = int(rm[:, :G].sum().item())
    print(f"=== {'hot local expert' if hot else 'balanced'}: local pairs {local_pairs}, capacity {M_CAP}, "
          f"aligned rows {int(L['aligned'].sum().item())}, hottest expert {int(rm[:, :G].sum(0).max().item())} rows", flush=True)

    # numerics: new path vs per-expert fp32 reference, forward and all gradients
    gout = torch.randn(T, H, device=dev)
    out = moe_layer(hidden, p, rm, w1, w2, L)
    out1 = moe_layer_v1(hidden, p, rm, w1, w2, L)
    # the two data paths must agree row for row before anything else is compared
    x2 = GatherRows.apply(hidden, L["row_src"], L["src"], L["pos_cand"], L["valid_cand"])
    x1rows = hidden.index_select(0, (torch.arange(L["ids"].numel(), device=dev) // TOPK)[L["row_src"].clamp_min(0)])
    x1 = torch.where((L["row_src"] >= 0)[:, None], x1rows, torch.zeros((), dtype=bf16, device=dev))
    print(f"  [debug] x_pad v2 vs v1 rel {rel(x2, x1):.2e} | pos_cand vs sorted-order pos: "
          f"max |diff| {(L['pos_cand'][L['order']] - L['pos']).abs().max().item()} | "
          f"valid_cand sum {int(L['valid_cand'].sum().item())} vs m_indices>=0 {int((L['m_indices'] >= 0).sum().item())}", flush=True)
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
    grads_ref = [hidden_f.grad] + [w.grad for w in w1_f] + [w.grad for w in w2_f]
    e = [rel(a, b) for a, b in zip(grads_new, grads_ref)]
    print(f"  output rel err {rel(out, ref):.2e} | grad rel err: input {e[0]:.2e}, fc1 max {max(e[1:1 + G]):.2e}, "
          f"fc2 max {max(e[1 + G:]):.2e}", flush=True)

    # whole layer back to back, no synchronisation in between
    def once():
        h = hidden.detach().requires_grad_()
        moe_layer(h, p, rm, w1, w2, L).backward(gout)
    gpu_ms, cpu_ms = timed_call(once)
    print(f"  whole MoE layer fwd+bwd (permute + 6 GEMMs + unpermute): {gpu_ms:.2f} ms gpu, "
          f"{cpu_ms:.2f} ms host per call (equal numbers = a synchronisation inside)", flush=True)
    for w in w1 + w2:
        w.grad = None

    if not hot:
        # per-op costs of the data path and of the GEMM backward, to see what has to be fused
        x_pad = GatherRows.apply(hidden.detach(), L["row_src"], L["src"], L["pos_cand"], L["valid_cand"])
        y = experts_forward(x_pad, L["m_indices"], L["aligned"], [w.detach() for w in w1], [w.detach() for w in w2])
        w1s = torch.stack([w.detach() for w in w1]); w2s = torch.stack([w.detach() for w in w2])
        g_pad = torch.randn(M_CAP, H, device=dev).to(bf16)
        gh = torch.randn(M_CAP, N1, device=dev).to(bf16)
        v_all = y.index_select(0, L["pos_cand"])                                     # [T*TOPK, H]
        ops = {
            "gather y rows for ALL candidates (262144 x 2048)": lambda: y.index_select(0, L["pos_cand"]),
            "sum over topk [T,8,H]": lambda: v_all.view(T, TOPK, H).sum(1),
            "x_pad gather (81920 rows)": lambda: hidden.detach().index_select(0, (torch.arange(T * TOPK, device=dev) // TOPK)[L["src"]]),
            "stack 32 experts fc1 (201 MB)": lambda: torch.stack([w.detach() for w in w1]),
            "transpose-copy fc1 stack": lambda: w1s.transpose(1, 2).contiguous(),
            "dgrad fc1 GEMM (nt, W1^T)": lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(gh, w1s.transpose(1, 2).contiguous(), torch.empty(M_CAP, H, device=dev, dtype=bf16), L["m_indices"]),
            "wgrad fc1 GEMM (k-grouped)": lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(gh, x_pad, torch.empty(G, N1, H, device=dev, dtype=bf16), None, L["aligned"]),
            "silu backward pieces on [M,1536]": lambda: (torch.sigmoid(gh[:, :FFN]) + torch.sigmoid(gh[:, :FFN]) * (1 - torch.sigmoid(gh[:, :FFN])) * gh[:, :FFN]),
            "grad split to 32 leaves (unbind+copy)": lambda: [w.detach().copy_(s) for w, s in zip(w1, torch.empty(G, N1, H, device=dev, dtype=bf16).unbind(0))],
            "argsort 262144 keys": lambda: torch.argsort(L["key"], stable=True),
        }
        print("  per-op:", flush=True)
        for name, fn in ops.items():
            ms, cpu = timed_call(fn, iters=8)
            print(f"    {name:52s} {ms:6.2f} ms   host {cpu:5.2f} ms", flush=True)

    # where the time goes, and whether every iteration survives (a synchronisation after each)
    names = ["layout", "x_pad gather", "fc1 GEMM", "activation", "fc2 GEMM", "unpermute", "backward"]
    for it in range(4):
        marks = []

        def tick():
            ev = torch.musa.Event(enable_timing=True)
            ev.record()
            marks.append(ev)

        try:
            h = hidden.detach().requires_grad_()
            tick()
            moe_layer(h, p, rm, w1, w2, L, tick).backward(gout)
            tick()
            torch.musa.synchronize()
        except Exception as exc:
            torch.musa.synchronize()
            print(f"  staged iteration {it} FAILED: {repr(exc)[:400]}", flush=True)
            break
        if it == 3:
            parts = [marks[i].elapsed_time(marks[i + 1]) for i in range(len(marks) - 1)]
            print("  breakdown (4th call): " + ", ".join(f"{n} {t:.2f}" for n, t in zip(names, parts)) + " ms", flush=True)
    for w in w1 + w2:
        w.grad = None
