"""Exercise the installed hooks of qwen_deepgemm_moe.py on one GPU against a per-expert reference,
without Megatron's parallel state: real Megatron classes get patched by install(), then driven by
stand-in dispatcher and experts objects that carry just the attributes the hooks read.

    QWEN_DEEPGEMM=1 python3 test_deepgemm_moe_install.py
"""
import os
import types

import torch
import torch_musa  # noqa: F401
import torch.nn.functional as F

assert os.environ.get("QWEN_DEEPGEMM") == "1", "run with QWEN_DEEPGEMM=1"
import qwen_deepgemm_moe as qdg  # noqa: E402

qdg.install()
from megatron.core.transformer.moe import token_dispatcher, experts as E  # noqa: E402

assert E.TEGroupedMLP.forward.__name__ == "experts_forward", "TEGroupedMLP.forward was not replaced"
assert token_dispatcher.MoEAllGatherTokenDispatcher.dispatch_postprocess.__name__ == "dispatch_postprocess"

dev = torch.device("musa:0")
bf16 = torch.bfloat16
T, TOPK, E_TOTAL, FIRST, G, H, FFN = 8192, 8, 128, 0, 32, 2048, 768     # one EP rank's worth of tokens
torch.manual_seed(0)


class FakeLinear:
    """Stand-in for TE's grouped linear: the per-expert weights under TE's attribute names."""

    def __init__(self, n_in, n_out, name):
        setattr(self, name, torch.nn.ParameterList(
            [(torch.randn(n_out, n_in, device=dev) * 0.02).to(bf16).requires_grad_() for _ in range(G)]))


cfg = types.SimpleNamespace(add_bias_linear=False, gated_linear_unit=True, activation_func=F.silu,
                            moe_router_topk=TOPK, moe_mlp_glu_interleave_size=None,
                            activation_func_clamp_value=None, glu_linear_offset=0.0)


def run(ep_first, name):
    """ep_first: index of this rank's first expert (non-zero exercises the offset arithmetic)."""
    qdg._FLAG.clear(); qdg._STATS["calls"] = 0; qdg._STATS["reported"] = False
    fc1, fc2 = FakeLinear(H, 2 * FFN, "weight1"), FakeLinear(FFN, H, "weight2")
    ex = types.SimpleNamespace(linear_fc1=fc1, linear_fc2=fc2)
    logits = torch.randn(T, E_TOTAL, device=dev)
    idx = logits.topk(TOPK, dim=1).indices
    rm = torch.zeros(T, E_TOTAL, dtype=torch.bool, device=dev).scatter_(1, idx, True)
    probs = torch.where(rm, torch.softmax(logits.float(), -1), torch.zeros(T, E_TOTAL, device=dev)).to(bf16)
    hidden = (torch.randn(T, H, device=dev) * 0.5).to(bf16).requires_grad_()
    gout = torch.randn(T, H, device=dev).to(bf16)
    # token_dispatch() leaves the EP-gathered routing map on the dispatcher before dispatch_postprocess
    disp = types.SimpleNamespace(config=cfg, local_expert_indices=list(range(ep_first, ep_first + G)), routing_map=rm)

    D = token_dispatcher.MoEAllGatherTokenDispatcher
    x_pad, meta, pp = D.dispatch_postprocess(disp, hidden, probs)
    assert pp is None and isinstance(meta, qdg.Meta), (type(meta), pp)
    L = meta.L
    # stage check 1: every data row must be a bitwise copy of its candidate token's hidden row
    rs = L.row_src.long()
    n_valid_rows = int((rs >= 0).sum().item())
    xr = hidden.detach()[(rs.clamp_min(0) // TOPK)]
    same = (x_pad[rs >= 0] == xr[rs >= 0]).all().item() if n_valid_rows else None
    # and the row each candidate points at must be the row that carries it
    pos = L.pos_cand.long()
    back = torch.full((L.m_cap,), -1, dtype=torch.int64, device=dev)
    back.index_copy_(0, pos.clamp_max(L.m_cap - 1), torch.arange(pos.numel(), device=dev))
    consistent = int(((rs >= 0) & (back.clamp_min(0) != rs)).sum().item())
    mi_valid = int((L.m_indices >= 0).sum().item())
    print(f"  [debug {name}] valid data rows {n_valid_rows} (local pairs {int(rm[:, ep_first:ep_first + G].sum().item())}), "
          f"bitwise copy of source rows: {same}, row_src/pos_cand inconsistent rows: {consistent}, m_indices>=0 rows: {mi_valid}, "
          f"aligned[:G].sum() {int(L.aligned.sum().item())}", flush=True)
    y, bias = E.TEGroupedMLP.forward(ex, x_pad, meta, pp)
    assert bias is None
    # stage check 2: expert rows against the per-expert fp32 formula, candidate by candidate
    ids_all = rm.to(torch.int32).topk(TOPK, dim=1).indices
    e_local = (ids_all - ep_first).reshape(-1)
    worst_h, worst_y, n_rows = 0.0, 0.0, 0
    for e in range(G):
        cand = ((e_local == e)).nonzero().squeeze(1)
        if cand.numel() == 0:
            continue
        rows = pos[cand]
        xr_ = x_pad[rows].float()
        w1f_, w2f_ = fc1.weight1[e].detach().float(), fc2.weight2[e].detach().float()
        h_ref = xr_ @ w1f_.t()
        y_ref = (F.silu(h_ref[:, :FFN]) * h_ref[:, FFN:]) @ w2f_.t()
        worst_y = max(worst_y, ((y[rows].float() - y_ref).norm() / y_ref.norm()).item())
        n_rows += cand.numel()
    print(f"  [debug {name}] expert rows checked {n_rows}: worst y rel err vs per-expert formula {worst_y:.2e}", flush=True)
    out = D.combine_preprocess(disp, y)
    # stage check 3: the unpermuted output against a plain torch weighted sum over the same rows
    # (indexed by the rows' POSITIONS; an earlier version indexed by the probabilities and blamed MUSA)
    pc = meta.p_cand
    out_torch = (torch.index_select(y, 0, L.pos_cand.long()) * pc[:, None]).view(T, TOPK, H).float().sum(1)
    out2 = qdg.Unpermute.apply(y, pc, L)
    out3 = torch.empty(T, H, device=dev, dtype=bf16)
    qdg._token_sum[(T, H // 1024)](L.pos_cand, pc, y, out3, TOPK, H, 1024)
    torch.musa.synchronize()
    print(f"  [debug {name}] combine vs torch weighted sum rel {((out.float() - out_torch).norm() / out_torch.norm()).item():.2e}; "
          f"fresh Unpermute.apply vs torch {((out2.float() - out_torch).norm() / out_torch.norm()).item():.2e}; "
          f"direct kernel vs torch {((out3.float() - out_torch).norm() / out_torch.norm()).item():.2e}; "
          f"norms out {float(out.float().norm()):.3e} torch {float(out_torch.norm()):.3e}; "
          f"y contiguous {y.is_contiguous()} dtype {y.dtype} shape {tuple(y.shape)}; pos_cand dtype {L.pos_cand.dtype} "
          f"min {int(L.pos_cand.min().item())} max {int(L.pos_cand.max().item())}; pc nonzero {int((pc != 0).sum().item())}; "
          f"probs row sums (first 3) {[round(float(v), 3) for v in probs.float().sum(1)[:3].tolist()]}", flush=True)
    out.backward(gout)
    grads_new = [hidden.grad.clone()] + [w.grad.clone() for w in fc1.weight1] + [w.grad.clone() for w in fc2.weight2]
    hidden.grad = None
    for w in list(fc1.weight1) + list(fc2.weight2):
        w.grad = None

    # reference: per expert in fp32, this rank's experts only
    out_ref = torch.zeros(T, H, device=dev)
    hf = hidden.detach().float().requires_grad_()
    w1f = [w.detach().float().requires_grad_() for w in fc1.weight1]
    w2f = [w.detach().float().requires_grad_() for w in fc2.weight2]
    for e in range(G):
        tok = rm[:, ep_first + e].nonzero().squeeze(1)
        if tok.numel() == 0:
            continue
        x = hf[tok] @ w1f[e].t()
        act = F.silu(x[:, :FFN]) * x[:, FFN:]
        out_ref.index_add_(0, tok, (act @ w2f[e].t()) * probs[tok, ep_first + e, None].float())
    out_ref.backward(gout.float())
    grads_ref = [hf.grad] + [w.grad for w in w1f] + [w.grad for w in w2f]

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()
    e = [rel(a, b) for a, b in zip(grads_new, grads_ref)]
    qdg._step_report()
    print(f"{name}: local pairs {int(rm[:, ep_first:ep_first + G].sum().item())}, output rel err {rel(out, out_ref):.2e}, "
          f"grad rel err: input {e[0]:.2e}, fc1 max {max(e[1:1 + G]):.2e}, fc2 max {max(e[1 + G:]):.2e}", flush=True)


run(0, "experts 0-31")
run(96, "experts 96-127 (offset)")
