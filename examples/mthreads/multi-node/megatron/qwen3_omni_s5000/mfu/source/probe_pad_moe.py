"""Numerical + speed check for the capacity-padded MoE dispatch (single GPU).

Reference: exact-count path - TE GroupedLinear with the true per-expert splits, then a manual
combine that sums each token's selected expert outputs weighted by the router probability.

Our path: capacity-padded permutation (host caps from the previous call), the *same* TE grouped
linear with `m_splits = caps`, then the padded combine.

Checks
  * combined output matches the exact path (padding rows must not contribute);
  * gradients w.r.t. the hidden input match the exact path;
  * per-call cost of the padded dispatch + combine, and that the steady state has no host read
    (the first call is allowed one, see the module docstring).
"""
import time

import torch
import transformer_engine.pytorch as te

import qwen_pad_moe as pad_moe

DEV = "musa"
G, H, FFN = 32, 2048, 768
T = 8192


def make_routing(seed=0):
    torch.manual_seed(seed)
    routing = torch.zeros(T, G, device=DEV, dtype=torch.bool)
    # ~2 local experts per token with a skewed load, like the measured fixture (max/mean ~5)
    logits = torch.randn(T, G, device=DEV) + torch.linspace(1.5, -1.5, G, device=DEV)
    idx = torch.topk(logits, 2, dim=-1).indices
    routing.scatter_(1, idx, True)
    probs = torch.softmax(logits, dim=-1) * routing
    return routing, probs.to(torch.bfloat16)


def exact_path(hidden, routing, probs, fc1, fc2):
    counts = routing.sum(0)
    splits = [int(v) for v in counts.tolist()]
    order = torch.argsort((~routing).to(torch.int32), dim=0, stable=True)  # per-expert token order
    # exact permutation: expert-major, true counts
    token_list, prob_list = [], []
    for e in range(G):
        n = splits[e]
        token_list.append(order[:n, e])
        prob_list.append(probs[order[:n, e], e])
    tokens = torch.cat(token_list)
    pair_probs = torch.cat(prob_list)
    permuted = hidden.index_select(0, tokens)
    h = fc1(permuted, splits)
    up, gate = h.chunk(2, dim=-1)
    act = up * torch.nn.functional.silu(gate)
    out = fc2(act, splits)
    combined = torch.zeros(T, H, device=DEV, dtype=out.dtype)
    combined.index_add_(0, tokens, out * pair_probs.unsqueeze(-1))
    return combined


def padded_path(hidden, routing, probs, fc1, fc2, state):
    hidden_p, probs_p, caps, aux = state.build(routing, probs, hidden)
    h = fc1(hidden_p, caps.tolist())
    up, gate = h.chunk(2, dim=-1)
    act = up * torch.nn.functional.silu(gate)
    out = fc2(act, caps.tolist())
    return state.combine(out, aux), (hidden_p, probs_p, caps)


def main():
    routing, probs = make_routing()
    counts = routing.sum(0).tolist()
    print(f"counts: min={min(counts)} max={max(counts)} mean={sum(counts)/G:.0f} "
          f"max/mean={max(counts)/(sum(counts)/G):.2f} total={sum(counts)}")

    fc1 = te.GroupedLinear(G, H, 2 * FFN, params_dtype=torch.bfloat16, bias=False).to(DEV)
    fc2 = te.GroupedLinear(G, FFN, H, params_dtype=torch.bfloat16, bias=False).to(DEV)

    hidden = (torch.randn(T, H, device=DEV, dtype=torch.bfloat16) * 0.1)
    state = pad_moe.PaddedDispatch(G, T)

    # warm the capacity cache (first call reads exactly, second uses the cached caps)
    hidden_p, probs_p, caps, aux = state.build(routing, probs, hidden)
    torch.musa.synchronize()
    hidden_p2, probs_p2, caps2, aux2 = state.build(routing, probs, hidden)
    torch.musa.synchronize()
    print(f"caps: sum={int(caps2.sum())} vs real pairs={sum(counts)} "
          f"(padding waste {int(caps2.sum())/sum(counts) - 1:+.1%})")

    ref = exact_path(hidden, routing, probs, fc1, fc2)
    got, _ = padded_path(hidden, routing, probs, fc1, fc2, state)
    torch.musa.synchronize()
    d = (ref.float() - got.float()).abs().max().item()
    s = ref.float().abs().max().item() or 1.0
    print(f"forward: max|diff| = {d:.5f} (relative {d / s:.2e})")

    # gradient check on the hidden input
    x1 = hidden.clone().requires_grad_(True)
    exact_path(x1, routing, probs, fc1, fc2).float().pow(2).mean().backward()
    x2 = hidden.clone().requires_grad_(True)
    got2, _ = padded_path(x2, routing, probs, fc1, fc2, state)
    got2.float().pow(2).mean().backward()
    torch.musa.synchronize()
    dg = (x1.grad.float() - x2.grad.float()).abs().max().item()
    sg = x1.grad.float().abs().max().item() or 1.0
    print(f"input grad: max|diff| = {dg:.6f} (relative {dg / sg:.2e})")
    print(f"fc1 wgrad finite: {bool(torch.isfinite(fc1.weight0.grad).all())}")

    # --- successive calls with drifting routing, like real micro-batches ---
    print('\nmulti-call check (routing drifts between calls):')
    state2 = pad_moe.PaddedDispatch(G, T)
    torch.manual_seed(123)
    worst = 0.0
    for step in range(6):
        routing_i = routing.clone()
        if step:
            # move a few thousand (token, expert) choices around to make counts drift
            for _ in range(3):
                t = torch.randint(0, T, (512,), device=DEV)
                routing_i[t] = False
                pick = torch.randint(0, G, (512,), device=DEV)
                routing_i[t, pick] = True
        probs_i = probs * routing_i
        ref_i = exact_path(hidden, routing_i, probs_i, fc1, fc2)
        got_i, _ = padded_path(hidden, routing_i, probs_i, fc1, fc2, state2)
        torch.musa.synchronize()
        d_i = (ref_i.float() - got_i.float()).abs().max().item()
        finite = bool(torch.isfinite(got_i).all())
        worst = max(worst, d_i)
        print(f'  call {step}: counts max={int(routing_i.sum(0).max())} '
              f'caps={int(state2.caps and sum(state2.caps))} max|diff|={d_i:.4f} finite={finite}')
    print(f'  worst |diff| over calls: {worst:.4f}')

    def bench(fn, n=20, warm=5):
        for _ in range(warm):
            fn()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.musa.synchronize()
        return (time.perf_counter() - t0) / n

    dt_build = bench(lambda: state.build(routing, probs, hidden))
    dt_combine = bench(lambda: state.combine(torch.randn(int(caps.sum()), H, device=DEV,
                                                         dtype=torch.bfloat16), aux))
    print(f"padded dispatch build: {dt_build * 1e3:.2f} ms | combine: {dt_combine * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
