"""Exercise the installed hooks of qwen_deepgemm_moe.py on one GPU against a per-expert reference.

Real Megatron classes throughout: install() patches them, the experts are a real TEGroupedMLP
built under a single-process parallel state (so the weight layout is the trainer's: one Parameter
per expert under weight0 .. weight31 in this image), and only the dispatcher is a stand-in
carrying the attributes the hook reads.

    QWEN_DEEPGEMM=1 python3 test_deepgemm_moe_install.py
"""
import os
import types

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist
import torch.nn.functional as F

assert os.environ.get("QWEN_DEEPGEMM") == "1", "run with QWEN_DEEPGEMM=1"
for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29779")):
    os.environ.setdefault(k, v)
dist.init_process_group(backend="gloo", rank=0, world_size=1)
import qwen_deepgemm_moe as qdg  # noqa: E402

qdg.install()
from megatron.core import parallel_state  # noqa: E402
parallel_state.initialize_model_parallel(1, 1)
from megatron.core.transformer.moe import token_dispatcher, experts as E  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.core.extensions.transformer_engine import (  # noqa: E402
    TEColumnParallelGroupedLinear, TERowParallelGroupedLinear)
from megatron.core.transformer.enums import AttnBackend  # noqa: E402
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402

assert E.TEGroupedMLP.forward.__name__ == "experts_forward", "TEGroupedMLP.forward was not replaced"
assert token_dispatcher.MoEAllGatherTokenDispatcher.dispatch_postprocess.__name__ == "dispatch_postprocess"

dev = torch.device("musa:0")
bf16 = torch.bfloat16
T, TOPK, E_TOTAL, G, H, FFN = 8192, 8, 128, 32, 2048, 768     # one EP rank's worth of tokens
torch.manual_seed(0)

cfg = TransformerConfig(num_layers=2, hidden_size=H, num_attention_heads=16, num_moe_experts=E_TOTAL,
                        moe_router_topk=TOPK, moe_ffn_hidden_size=FFN, gated_linear_unit=True,
                        activation_func=F.silu, add_bias_linear=False, moe_grouped_gemm=True,
                        moe_token_dispatcher_type="allgather", expert_model_parallel_size=1,
                        attention_backend=AttnBackend.flash, params_dtype=bf16)
EXPERTS = E.TEGroupedMLP(
    num_local_experts=G, config=cfg,
    submodules=E.GroupedMLPSubmodules(linear_fc1=TEColumnParallelGroupedLinear,
                                      linear_fc2=TERowParallelGroupedLinear, activation_func=None),
    pg_collection=ProcessGroupCollection.use_mpu_process_groups()).to(dev)
with torch.no_grad():
    for p in EXPERTS.parameters():
        p.data.normal_(0.0, 0.02)


def W(linear, e):
    return qdg._expert_weights(linear, G)[e]

def run(ep_first, name):
    """ep_first: index of this rank's first expert (non-zero exercises the offset arithmetic)."""
    qdg._FLAG.clear(); qdg._STATS["calls"] = 0; qdg._STATS["reported"] = False
    # Dirty memory first: the training allocator hands out reused blocks, and a kernel that merely
    # skips gap rows leaves whatever was there (r262: NaN weight gradients on one rank). Fill
    # buffers of the sizes the module allocates with NaN and release them, so its torch.empty()
    # calls are likely to get those blocks back.
    for _ in range(3):
        junk = [torch.full((n,), float("nan"), device=dev, dtype=bf16) for n in (26240 * 2048, 26240 * 1536, 26240 * 768)]
        junk = None
    fc1, fc2, ex = EXPERTS.linear_fc1, EXPERTS.linear_fc2, EXPERTS
    # probabilities that carry grad from the router, as in training; softmax * mask, not where
    logits = torch.randn(T, E_TOTAL, device=dev, requires_grad=True)
    idx = logits.detach().topk(TOPK, dim=1).indices
    rm = torch.zeros(T, E_TOTAL, dtype=torch.bool, device=dev).scatter_(1, idx, True)
    probs = (torch.softmax(logits.float(), -1) * rm).to(bf16)
    hidden = (torch.randn(T, H, device=dev) * 0.5).to(bf16).requires_grad_()
    gout = torch.randn(T, H, device=dev).to(bf16)
    # token_dispatch() leaves the EP-gathered routing map on the dispatcher before dispatch_postprocess
    disp = types.SimpleNamespace(config=cfg, local_expert_indices=list(range(ep_first, ep_first + G)), routing_map=rm)

    D = token_dispatcher.MoEAllGatherTokenDispatcher
    disp_in, meta, pp = D.dispatch_postprocess(disp, hidden, probs)
    assert pp is None and isinstance(meta, qdg.Meta), (type(meta), pp)
    assert disp_in is hidden, "the gathered hidden states should travel unchanged as the dispatched input"
    L = meta.L
    # Megatron's AllGather returns a view of a buffer it reuses. Overwrite it right after the
    # dispatch, as the next layer's gather would, and build every reference from the values that
    # were there: the module must not read this buffer again in backward (r261-r264 did).
    hidden_val = hidden.detach().clone()
    with torch.no_grad():
        hidden.copy_(torch.full_like(hidden, float("nan")))
    # stage check 1: every data row must be a bitwise copy of its candidate token's hidden row
    # (the row gather now lives inside ExpertsFC1; Permute is the same kernel, kept for this check)
    x_pad = qdg.Permute.apply(meta.hidden, L)
    rs = L.row_src.long()
    n_valid_rows = int((rs >= 0).sum().item())
    xr = meta.hidden.detach()[(rs.clamp_min(0) // TOPK)]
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
    pc = meta.p_cand
    worst_h, worst_y, n_rows = 0.0, 0.0, 0
    for e in range(G):
        cand = ((e_local == e)).nonzero().squeeze(1)
        if cand.numel() == 0:
            continue
        rows = pos[cand]
        xr_ = x_pad[rows].float()
        w1f_, w2f_ = W(fc1, e).detach().float(), W(fc2, e).detach().float()
        h_ref = xr_ @ w1f_.t()
        # the experts' output already carries each candidate''s probability (applied on the activation)
        y_ref = ((F.silu(h_ref[:, :FFN]) * h_ref[:, FFN:]) @ w2f_.t()) * pc[cand, None].float()
        worst_y = max(worst_y, ((y[rows].float() - y_ref).norm() / y_ref.norm()).item())
        n_rows += cand.numel()
    print(f"  [debug {name}] expert rows checked {n_rows}: worst y rel err vs per-expert formula {worst_y:.2e}", flush=True)
    # the stock tail of the dispatcher: token_combine = the EP reduce-scatter, cast to
    # self.local_probs.dtype (which the hook must set). One process, so the scatter is a no-op if
    # the backend allows it at all.
    D = token_dispatcher.MoEAllGatherTokenDispatcher
    out = D.combine_preprocess(disp, y)
    try:
        disp.tp_ep_group = dist.group.WORLD
        D.token_combine(disp, out)
        torch.musa.synchronize()
        print(f"  [debug {name}] stock token_combine ran", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  [debug {name}] stock token_combine not exercised here: {repr(exc)[:160]}", flush=True)
    # stage check 3: the unpermuted output against a plain torch weighted sum over the same rows
    # (indexed by the rows' POSITIONS; an earlier version indexed by the probabilities and blamed MUSA)
    pc = meta.p_cand
    out_torch = (torch.index_select(y, 0, L.pos_cand.long()) * L.valid[:, None]).view(T, TOPK, H).float().sum(1)
    out2 = qdg.Unpermute.apply(y, L)
    out3 = torch.empty(T, H, device=dev, dtype=bf16)
    qdg._token_sum[(T, H // 1024)](L.pos_cand, L.valid, y, out3, TOPK, H, 1024)
    torch.musa.synchronize()
    print(f"  [debug {name}] combine vs torch weighted sum rel {((out.float() - out_torch).norm() / out_torch.norm()).item():.2e}; "
          f"fresh Unpermute.apply vs torch {((out2.float() - out_torch).norm() / out_torch.norm()).item():.2e}; "
          f"direct kernel vs torch {((out3.float() - out_torch).norm() / out_torch.norm()).item():.2e}; "
          f"norms out {float(out.float().norm()):.3e} torch {float(out_torch.norm()):.3e}; "
          f"y contiguous {y.is_contiguous()} dtype {y.dtype} shape {tuple(y.shape)}; pos_cand dtype {L.pos_cand.dtype} "
          f"min {int(L.pos_cand.min().item())} max {int(L.pos_cand.max().item())}; pc nonzero {int((pc != 0).sum().item())}; "
          f"probs row sums (first 3) {[round(float(v), 3) for v in probs.detach().float().sum(1)[:3].tolist()]}", flush=True)
    out.backward(gout)
    grads_new = [hidden.grad.clone(), logits.grad.clone()] + [getattr(fc1, f"weight{i}").grad.clone() for i in range(G)] + [getattr(fc2, f"weight{i}").grad.clone() for i in range(G)]
    hidden.grad = None
    logits.grad = None
    for i in range(G):
        getattr(fc1, f"weight{i}").grad = None; getattr(fc2, f"weight{i}").grad = None

    # reference: per expert in fp32, this rank's experts only
    out_ref = torch.zeros(T, H, device=dev)
    logits_r = logits.detach().requires_grad_()
    probs_r = (torch.softmax(logits_r.float(), -1) * rm).to(bf16)
    hf = hidden_val.float().requires_grad_()
    w1f = [W(fc1, i).detach().float().requires_grad_() for i in range(G)]
    w2f = [W(fc2, i).detach().float().requires_grad_() for i in range(G)]
    for e in range(G):
        tok = rm[:, ep_first + e].nonzero().squeeze(1)
        if tok.numel() == 0:
            continue
        x = hf[tok] @ w1f[e].t()
        act = F.silu(x[:, :FFN]) * x[:, FFN:]
        out_ref.index_add_(0, tok, (act @ w2f[e].t()) * probs_r[tok, ep_first + e, None])
    out_ref.backward(gout.float())
    grads_ref = [hf.grad, logits_r.grad] + [w.grad for w in w1f] + [w.grad for w in w2f]

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()
    names = ["input"] + ["logits"] + [f"fc1[{i}]" for i in range(G)] + [f"fc2[{i}]" for i in range(G)]
    bad = [(n, float(a.float().norm()), int(torch.isnan(a.float()).sum() + torch.isinf(a.float()).sum()),
            float(b.float().norm()), int(torch.isnan(b.float()).sum() + torch.isinf(b.float()).sum()))
           for n, a, b in zip(names, grads_new, grads_ref) if not (a.float().isfinite().all() and rel(a, b) < 1e-2)]
    print(f"  [debug {name}] first bad grads (name, |module|, nonfinite, |ref|, nonfinite): {bad[:6]}", flush=True)
    e = [rel(a, b) for a, b in zip(grads_new, grads_ref)]
    qdg._step_report()
    print(f"{name}: local pairs {int(rm[:, ep_first:ep_first + G].sum().item())}, output rel err {rel(out, out_ref):.2e}, "
          f"grad rel err: input {e[0]:.2e}, logits {e[1]:.2e}, fc1 max {max(e[2:2 + G]):.2e}, fc2 max {max(e[2 + G:]):.2e}", flush=True)


run(0, "experts 0-31")
run(96, "experts 96-127 (offset)")
