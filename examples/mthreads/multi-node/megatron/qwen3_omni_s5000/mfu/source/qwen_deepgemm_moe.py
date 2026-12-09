"""MoE experts without host synchronisation: DeepGEMM grouped GEMMs for the experts, small Triton
kernels for everything around them, installed over Megatron's TEGroupedMLP and AllGather dispatcher.

QWEN_DEEPGEMM=1 enables it (launcher knob DEEPGEMM=1). Why it exists: TE's grouped GEMM needs the
per-expert token counts on the host, and getting them there is the counts.cpu() in
dispatch_postprocess -- two per MoE layer per micro-batch, the largest wall on the two-node and
four-node runs (0.26-0.37 s of CPU-blocked time per micro-batch per stage). deep_gemm in the
training image takes the group of every row from a device tensor for all three GEMMs of an expert
layer; measured on this run's shapes at 7.12 ms per layer against TE's 7.03, with at most 0.03 ms
of host time per launch. qwen_deepgemm_moe_v3.py is the single-GPU version with the reference
check (output and all gradients within 4e-3 of a per-expert fp32 reference).

Layout, all fixed shapes because nothing may be sized from the device: the candidates are the
[T, topk] (token, expert) pairs in token-major order; a stable argsort by local expert puts this
rank's pairs first in 128-aligned blocks (DeepGEMM's contiguous layout, gap rows marked -1 in
m_indices) and the other ranks' pairs last. The permutation is a gather in destination order
through a small index table, so gap rows are zero by construction -- the k-grouped weight gradient
is taken over the 128-aligned blocks and needs that. The buffers are sized for the mean number of
local rows times a margin; a layer that outgrows it is reported at the end of the step (one
synchronisation per step, deliberately) instead of being computed wrongly in silence.

What Megatron sees: dispatch_postprocess returns (x_pad, meta, None); the MoE layer hands the
three through to the experts unchanged; TEGroupedMLP.forward is replaced and returns (y, None)
with meta attached to y; combine_preprocess reads it back. The probabilities are applied on the
expert output here and on the fc2 input in TE; fc2 is linear, so the two agree.

Rules learned the hard way on this stack (each cost seconds or correctness):
  * torch.bincount, boolean-mask indexing and nonzero() synchronise -- never in this path.
  * scatter_add_ / index_add_ serialise on MUSA when many elements hit one address.
  * index_copy_ takes a serialising path on duplicate destinations.
  * topk has no uint8 kernel.
"""
import os
import time

import torch
import triton
import triton.language as tl

# ----------------------------------------------------------------------------- state and knobs
_ENABLED = os.environ.get("QWEN_DEEPGEMM", "0") == "1"
_MARGIN = float(os.environ.get("QWEN_DEEPGEMM_CAP_MARGIN", "1.25"))
_CHECK_EVERY = int(os.environ.get("QWEN_DEEPGEMM_CHECK_EVERY", "0"))   # 0: derive from micro-batches per step
_STATS = {"calls": 0, "reported": False}
_FLAG = {}            # device counters read once per step: overflow, max aligned rows
_ALIGN = None


def _deep_gemm():
    import deep_gemm
    return deep_gemm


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


def _pow2_block(n):
    b = 1024
    while n % b:
        b //= 2
    return b


# ----------------------------------------------------------------------------- autograd pieces
class Permute(torch.autograd.Function):
    """x_pad[r] = hidden[token of candidate row_src[r]], zero at gap rows."""

    @staticmethod
    def forward(ctx, hidden, L):
        ctx.L = L
        x_pad = torch.empty(L.m_cap, L.H, device=hidden.device, dtype=hidden.dtype)
        _gather_rows[(L.m_cap, L.H // L.blk)](L.row_src, L.tok, hidden, hidden, x_pad, L.H, L.blk, False)
        return x_pad

    @staticmethod
    def backward(ctx, g):
        L = ctx.L
        gh = torch.empty(L.T, L.H, device=g.device, dtype=g.dtype)
        _token_sum[(L.T, L.H // L.blk)](L.pos_cand, L.valid, g, gh, L.topk, L.H, L.blk)
        return gh, None


class Unpermute(torch.autograd.Function):
    """out[t] = sum_k p[t, k] * y[pos[t, k, :]] over this rank's candidates."""

    @staticmethod
    def forward(ctx, y, p_cand, L):
        ctx.save_for_backward(p_cand)
        ctx.L = L
        out = torch.empty(L.T, L.H, device=y.device, dtype=y.dtype)
        _token_sum[(L.T, L.H // L.blk)](L.pos_cand, p_cand, y, out, L.topk, L.H, L.blk)
        return out

    @staticmethod
    def backward(ctx, g):
        (p_cand,) = ctx.saved_tensors
        L = ctx.L
        gy = torch.empty(L.m_cap, L.H, device=g.device, dtype=g.dtype)
        _gather_rows[(L.m_cap, L.H // L.blk)](L.row_src, L.tok, g, p_cand, gy, L.H, L.blk, True)
        return gy, None, None


class SwiGLU(torch.autograd.Function):
    """act = silu(h[:, :F]) * h[:, F:], first half gated as in TEGroupedMLP."""

    @staticmethod
    def forward(ctx, h):
        ctx.save_for_backward(h)
        n1, f = h.shape[1], h.shape[1] // 2
        act = torch.empty(h.shape[0], f, device=h.device, dtype=h.dtype)
        b = _pow2_block(f)
        _swiglu_fwd[(h.shape[0], f // b)](h, act, n1, f, b)
        return act

    @staticmethod
    def backward(ctx, dact):
        (h,) = ctx.saved_tensors
        n1, f = h.shape[1], h.shape[1] // 2
        dh = torch.empty(h.shape[0], n1, device=h.device, dtype=h.dtype)
        b = _pow2_block(f)
        _swiglu_bwd[(h.shape[0], f // b)](h, dact, dh, n1, f, b)
        return dh


class GroupedGEMM(torch.autograd.Function):
    """out = a @ W[g]^T per row group. dA = g @ W (nt with the transposed weight), dW[g] = g^T @ a."""

    @staticmethod
    def forward(ctx, a, w_stack, m_idx, aligned_counts, w_source):
        ctx.save_for_backward(a)
        ctx.w_source, ctx.m_idx, ctx.aligned_counts = w_source, m_idx, aligned_counts
        out = torch.empty(a.shape[0], w_stack.shape[1], device=a.device, dtype=a.dtype)
        _deep_gemm().m_grouped_bf16_gemm_nt_contiguous(a, w_stack, out, m_idx)
        return out

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        dg = _deep_gemm()
        w = torch.stack([p.detach() for p in ctx.w_source])      # rebuilt, never saved across micro-batches
        da = torch.empty(a.shape[0], w.shape[2], device=g.device, dtype=g.dtype)
        dg.m_grouped_bf16_gemm_nt_contiguous(g, w.transpose(1, 2).contiguous(), da, ctx.m_idx)
        dw = torch.empty(w.shape[0], w.shape[1], w.shape[2], device=g.device, dtype=g.dtype)
        dg.k_grouped_bf16_gemm_tn_contiguous(g, a, dw, None, ctx.aligned_counts)
        return da, dw, None, None, None                          # StackBackward splits dw onto the experts


# ----------------------------------------------------------------------------- layout
class Layout:
    __slots__ = ("T", "H", "topk", "G", "m_cap", "blk", "row_src", "m_indices", "pos_cand", "valid",
                 "aligned", "ids", "tok", "aligned_total")


def build_layout(routing_map, first_expert, num_local, hidden, topk):
    global _ALIGN
    dev = routing_map.device
    T, E = routing_map.shape
    G = num_local
    n_cand = T * topk
    key = "tok"
    if key not in _FLAG:
        _FLAG[key] = (torch.arange(n_cand, device=dev) // topk).to(torch.int32)
        _FLAG["arange"] = torch.arange(n_cand, device=dev)
        _ALIGN = _deep_gemm().get_mk_alignment_for_contiguous_layout()
        m_cap = int(int(os.environ.get("QWEN_DEEPGEMM_M_CAP", "0")) or (
            (n_cand * G // routing_map.shape[1] * int(_MARGIN * 100) + 99) // 100 + _ALIGN - 1) // _ALIGN * _ALIGN)
        _FLAG["m_cap"] = m_cap
        _FLAG["overflow"] = torch.zeros((), dtype=torch.int32, device=dev)
        _FLAG["max_aligned"] = torch.zeros((), dtype=torch.int64, device=dev)
    m_cap = _FLAG["m_cap"]
    ids = routing_map.to(torch.int32).topk(topk, dim=1).indices                 # topk has no uint8 kernel
    local = ids - first_expert
    key_flat = torch.where((local >= 0) & (local < G), local, G).to(torch.int64).reshape(-1)
    order = torch.argsort(key_flat, stable=True)
    key_sorted = key_flat[order]
    bounds = torch.searchsorted(key_sorted, torch.arange(G + 2, device=dev))     # counts by binary search, no histogram
    counts = bounds[1:] - bounds[:-1]
    aligned = (counts + (_ALIGN - 1)) // _ALIGN * _ALIGN
    offs_aligned = torch.cumsum(aligned, 0) - aligned
    start_sorted = torch.cumsum(counts, 0) - counts
    rank = _FLAG["arange"] - start_sorted[key_sorted]
    pos_all = offs_aligned[key_sorted] + rank
    valid = key_sorted < G
    pos_scratch = torch.where(valid, pos_all, m_cap + rank)                      # each off-rank pair gets its own cell
    row_src = torch.full((m_cap + n_cand,), -1, dtype=torch.int32, device=dev)
    row_src.index_copy_(0, pos_scratch, order.to(torch.int32))                  # per data row: candidate index
    m_idx = torch.full((m_cap + n_cand,), -1, dtype=torch.int32, device=dev)
    m_idx.index_copy_(0, pos_scratch, key_sorted.to(torch.int32))
    pos_cand = torch.empty(n_cand, dtype=torch.int64, device=dev)
    pos_cand.index_copy_(0, order, torch.where(valid, pos_all, torch.full_like(pos_all, m_cap - 1)))
    L = Layout()
    L.T, L.H, L.topk, L.G, L.m_cap, L.blk = T, hidden, topk, G, m_cap, _pow2_block(hidden)
    # Two masks that must not be confused: `valid` is in sorted order (layout arithmetic above);
    # the weights below are read per CANDIDATE (token-major order), so they need the candidate-order mask.
    valid_cand = key_flat < G
    L.row_src, L.m_indices, L.pos_cand, L.valid = row_src[:m_cap], m_idx[:m_cap], pos_cand.to(torch.int32), valid_cand.to(torch.bfloat16)
    L.aligned, L.ids, L.tok = aligned[:G].to(torch.int32).contiguous(), ids, _FLAG["tok"]
    L.aligned_total = aligned[:G].sum()                                          # this rank's blocks only (a device scalar)
    _FLAG["overflow"] += (L.aligned_total > m_cap).to(torch.int32)
    _FLAG["max_aligned"] = torch.maximum(_FLAG["max_aligned"], L.aligned_total)
    return L


class Meta:
    __slots__ = ("L", "p_cand")

    def __init__(self, L, p_cand):
        self.L, self.p_cand = L, p_cand


def _step_report():
    """Once per step, on every rank: read the overflow counter with one synchronisation and fail
    loudly if any layer outgrew the row capacity (it would otherwise compute on dropped rows)."""
    if "overflow" not in _FLAG:
        return
    ov = int(_FLAG["overflow"].item())
    mx = int(_FLAG["max_aligned"].item())
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"QWEN_DEEPGEMM calls={_STATS['calls']} capacity={_FLAG['m_cap']} max_aligned_rows={mx} overflow={ov}", flush=True)
    _FLAG["overflow"].zero_()
    _FLAG["max_aligned"].zero_()
    if ov:
        raise RuntimeError(f"QWEN_DEEPGEMM: {ov} layer calls outgrew the row capacity {_FLAG['m_cap']} "
                           f"(largest aligned layout {mx} rows); raise QWEN_DEEPGEMM_CAP_MARGIN")


# ----------------------------------------------------------------------------- Megatron hooks
def install():
    if not _ENABLED:
        return
    import torch_musa  # noqa: F401
    from megatron.core.transformer.moe import token_dispatcher
    from megatron.core.transformer.moe import experts as _experts

    D = token_dispatcher.MoEAllGatherTokenDispatcher

    def dispatch_postprocess(self, hidden_states, probs):
        first, num = int(self.local_expert_indices[0]), len(self.local_expert_indices)
        cfg = self.config
        assert not cfg.add_bias_linear, "QWEN_DEEPGEMM: biases are not implemented"
        assert cfg.gated_linear_unit and cfg.activation_func == torch.nn.functional.silu, \
            "QWEN_DEEPGEMM: only the gated SwiGLU experts are implemented"
        assert getattr(cfg, "moe_mlp_glu_interleave_size", None) is None, "QWEN_DEEPGEMM: GLU interleaving not implemented"
        assert getattr(cfg, "activation_func_clamp_value", None) is None and getattr(cfg, "glu_linear_offset", 0.0) == 0.0
        L = build_layout(self.routing_map, first, num, hidden_states.shape[-1], cfg.moe_router_topk)
        p = probs.gather(1, L.ids.long()).reshape(-1)
        p_cand = torch.where(L.valid > 0, p, torch.zeros((), dtype=p.dtype, device=p.device))
        self.hidden_shape_before_permute = hidden_states.shape
        self.routing_map = None
        x_pad = Permute.apply(hidden_states, L)
        _STATS["calls"] += 1
        if globals().get("_PERIODIC") and _STATS["calls"] % globals()["_PERIODIC"] == 0:
            _step_report()
        return x_pad, Meta(L, p_cand), None

    def combine_preprocess(self, hidden_states):
        meta = getattr(hidden_states, "_qwen_dg_meta", None)
        if meta is None:
            raise RuntimeError("QWEN_DEEPGEMM: expert output without layout metadata (recompute order changed?)")
        return Unpermute.apply(hidden_states, meta.p_cand, meta.L)

    def experts_forward(self, permuted_local_hidden_states, meta, permuted_probs=None,
                        output_buffer=None, grad_input_buffer=None, routing_map=None):
        if output_buffer is not None or grad_input_buffer is not None:
            raise RuntimeError("QWEN_DEEPGEMM: zero-copy expert buffers are not supported")
        L = meta.L
        w1, w2 = list(self.linear_fc1.weight1), list(self.linear_fc2.weight2)
        assert w1[0].shape[1] == L.H and w1[0].shape[0] % 2 == 0, (w1[0].shape, L.H)
        h = GroupedGEMM.apply(permuted_local_hidden_states, torch.stack(w1), L.m_indices, L.aligned, w1)
        act = SwiGLU.apply(h)
        y = GroupedGEMM.apply(act, torch.stack(w2), L.m_indices, L.aligned, w2)
        y._qwen_dg_meta = meta
        if not _STATS["reported"] and int(os.environ.get("RANK", "0")) == 0:
            print(f"QWEN_DEEPGEMM active: DeepGEMM grouped GEMM + Triton permute, capacity {L.m_cap} rows, "
                  f"{L.G} local experts, T={L.T}, fc1 {tuple(w1[0].shape)}", flush=True)
            _STATS["reported"] = True
        return y, None

    D.dispatch_postprocess = dispatch_postprocess
    D.combine_preprocess = combine_preprocess
    _experts.TEGroupedMLP.forward = experts_forward

    # The once-per-step capacity check hangs on the metrics callback every rank already runs.
    try:
        import s5000_megatron_callback as _cb
        _orig_step_end = _cb.S5000MegatronCallback.on_step_end

        def on_step_end(self_cb):
            _step_report()
            return _orig_step_end(self_cb)

        _cb.S5000MegatronCallback.on_step_end = on_step_end
    except Exception as exc:  # noqa: BLE001
        print(f"QWEN_DEEPGEMM: step-end hook not available ({exc!r}); the capacity check runs every "
              f"{_CHECK_EVERY or 64} calls instead", flush=True)
        globals()["_PERIODIC"] = _CHECK_EVERY or 64
