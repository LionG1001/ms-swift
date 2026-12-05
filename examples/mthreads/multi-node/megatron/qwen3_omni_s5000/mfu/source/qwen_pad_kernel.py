"""Fused padded-MoE dispatch and combine in Triton (no chain of small torch ops on the host).

Measured background (2-node runs, delivered 18/30 config):
  * while the host blocks in counts.cpu() (~6.5 ms/layer) the GPU is busy only ~1 ms, i.e. it
    idles ~5.5 ms per layer (qwen_host_lead.py, r179);
  * the torch-op padded dispatch removed that sync but issued ~10 small ops from the host
    (2.1-2.6 ms with a deep queue), which starves the GPU the same way, and its scaled copy for
    the combine pushed DRAM to 98% (+26 s per step, r184).
So every step here is a kernel launch and nothing else, and nothing big is copied twice.

Layout: expert-major rows, expert e owns [offsets[e], offsets[e] + cap[e]); real pairs fill the
front of each block, the rest is padding with probability 0. Capacities come from the host (the
caller's per-step observation), so no device value is ever read on the host.
"""
import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------------------------
@triton.jit
def _rank_kernel(map_ptr, rank_ptr, T, E: tl.constexpr, BLOCK_T: tl.constexpr):
    """rank[t, e] = number of earlier tokens routed to expert e (one program per expert)."""
    e = tl.program_id(0)
    running = tl.zeros((), dtype=tl.int32)
    for t0 in tl.range(0, T, BLOCK_T):
        offs = t0 + tl.arange(0, BLOCK_T)
        m = tl.load(map_ptr + offs * E + e, mask=offs < T, other=0).to(tl.int32)
        c = tl.cumsum(m, axis=0)
        tl.store(rank_ptr + offs * E + e, running + c - m, mask=offs < T)
        running += tl.sum(m, axis=0)


@triton.jit
def _table_kernel(map_ptr, rank_ptr, probs_ptr, caps_ptr, offsets_ptr, starts_ptr,
                  token_ptr, prob_ptr, rows_ptr, E: tl.constexpr, BLOCK_E: tl.constexpr):
    """One program per token: fills row -> token, row -> prob and the token's list of rows.

    A pair beyond its expert's capacity is not written anywhere (it must not exist: the caller
    sizes the capacities so that nothing is dropped, and the per-token lists must stay dense).
    """
    t = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    e_mask = offs_e < E
    m = tl.load(map_ptr + t * E + offs_e, mask=e_mask, other=0)
    r = tl.load(rank_ptr + t * E + offs_e, mask=e_mask, other=0)
    cap = tl.load(caps_ptr + offs_e, mask=e_mask, other=0)
    start = tl.load(offsets_ptr + offs_e, mask=e_mask, other=0)
    keep = (m != 0) & (r < cap)
    slot = start + r
    p = tl.load(probs_ptr + t * E + offs_e, mask=e_mask, other=0.0)
    tl.store(token_ptr + slot, t + slot * 0, mask=keep)
    tl.store(prob_ptr + slot, p, mask=keep)
    base = tl.load(starts_ptr + t)
    before = tl.sum(tl.where(keep[None, :] & (offs_e[None, :] < offs_e[:, None]), 1, 0), axis=1)
    tl.store(rows_ptr + base + before, slot, mask=keep)


@triton.jit
def _row_copy_kernel(hidden_ptr, token_ptr, out_ptr, H: tl.constexpr, BLOCK_H: tl.constexpr):
    """out[r] = hidden[token[r]]."""
    r = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)
    tok = tl.load(token_ptr + r)
    row = tl.load(hidden_ptr + tok * H + offs_h, mask=offs_h < H, other=0.0)
    tl.store(out_ptr + r * H + offs_h, row, mask=offs_h < H)


@triton.jit
def _scatter_grad_kernel(grad_out_ptr, token_ptr, grad_in_ptr, H: tl.constexpr, BLOCK_H: tl.constexpr):
    """grad_in[token[r]] += grad_out[r] (fp32 accumulator: bf16 atomics are unsupported)."""
    r = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)
    tok = tl.load(token_ptr + r)
    g = tl.load(grad_out_ptr + r * H + offs_h, mask=offs_h < H, other=0.0).to(tl.float32)
    tl.atomic_add(grad_in_ptr + tok * H + offs_h, g, mask=offs_h < H)


@triton.jit
def _token_combine_kernel(src_ptr, starts_ptr, rows_ptr, probs_ptr, out_ptr,
                          H: tl.constexpr, MAXK: tl.constexpr, BLOCK_H: tl.constexpr):
    """out[t] = sum_k src[rows[starts[t] + k]] * prob[that row]; one program per token, no atomics."""
    t = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)
    start = tl.load(starts_ptr + t)
    end = tl.load(starts_ptr + t + 1)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in range(0, MAXK):
        if start + i < end:
            r = tl.load(rows_ptr + start + i)
            p = tl.load(probs_ptr + r).to(tl.float32)
            v = tl.load(src_ptr + r * H + offs_h, mask=offs_h < H, other=0.0).to(tl.float32)
            acc += v * p
    tl.store(out_ptr + t * H + offs_h, acc.to(out_ptr.dtype.element_ty), mask=offs_h < H)


# ----------------------------------------------------------------------------------------------
# autograd wrappers
# ----------------------------------------------------------------------------------------------
class _FusedGather(torch.autograd.Function):
    """out[r] = hidden[token_of_row[r]], fixed output shape [R, H]."""

    @staticmethod
    def forward(ctx, hidden, token_of_row, out):
        R, H = out.shape
        BLOCK_H = 512 if H % 512 == 0 else 256
        _row_copy_kernel[(R, triton.cdiv(H, BLOCK_H))](hidden, token_of_row, out, H, BLOCK_H=BLOCK_H)
        ctx.save_for_backward(token_of_row)
        ctx.shape = hidden.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (token_of_row,) = ctx.saved_tensors
        T, H = ctx.shape
        grad_in = torch.zeros(T, H, dtype=torch.float32, device=grad_out.device)
        BLOCK_H = 512 if H % 512 == 0 else 256
        R = grad_out.shape[0]
        _scatter_grad_kernel[(R, triton.cdiv(H, BLOCK_H))](
            grad_out.contiguous(), token_of_row, grad_in, H, BLOCK_H=BLOCK_H)
        return grad_in.to(grad_out.dtype), None, None


class _TokenCombine(torch.autograd.Function):
    """out[t] = sum over t's expert rows of expert_out[row] * prob[row]."""

    @staticmethod
    def forward(ctx, expert_out, starts, rows, prob_row, token_of_row, num_tokens):
        ctx.save_for_backward(prob_row, token_of_row)
        H = expert_out.shape[1]
        out = torch.empty(num_tokens, H, dtype=expert_out.dtype, device=expert_out.device)
        BLOCK_H = 512 if H % 512 == 0 else 256
        _token_combine_kernel[(num_tokens, triton.cdiv(H, BLOCK_H))](
            expert_out.contiguous(), starts, rows, prob_row, out, H=H, MAXK=8, BLOCK_H=BLOCK_H)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        prob_row, token_of_row = ctx.saved_tensors
        g = grad_out.index_select(0, token_of_row)
        return g.mul_(prob_row.unsqueeze(-1)), None, None, None, None, None


# ----------------------------------------------------------------------------------------------
# entry points
# ----------------------------------------------------------------------------------------------
def fused_dispatch_into(local_map, probs, hidden, caps_dev, offsets_dev, total_rows, bufs=None):
    """rank + table + gather: three launches. Returns (out, prob_row, token_of_row, starts, rows, bufs)."""
    T, E = local_map.shape
    H = hidden.shape[1]
    R = int(total_rows)
    dev = hidden.device
    if bufs is None or bufs["rank"].shape[0] != T or bufs["rank"].shape[1] != E:
        bufs = {"rank": torch.empty(T, E, dtype=torch.int32, device=dev)}
    # The row tables are saved for backward (gather and combine both read them), so they are
    # allocated per call: zeroing a shared buffer trips autograd's in-place check (r180/r181).
    # They are small: R int64 + R bf16 + R int64, ~1.5 MB at the real shapes.
    token = torch.zeros(R, dtype=torch.int64, device=dev)
    prob = torch.zeros(R, dtype=probs.dtype, device=dev)
    map_i8 = local_map.to(torch.int8) if local_map.dtype != torch.int8 else local_map
    hits = map_i8.to(torch.int32).sum(dim=1)
    starts = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    torch.cumsum(hits, 0, out=starts[1:])
    rows = torch.empty(R, dtype=torch.int64, device=dev)

    _rank_kernel[(E,)](map_i8, bufs["rank"], T, E=E, BLOCK_T=1024)
    BLOCK_E = 32 if E <= 32 else 64
    _table_kernel[(T,)](map_i8, bufs["rank"], probs, caps_dev, offsets_dev, starts,
                        token, prob, rows, E=E, BLOCK_E=BLOCK_E)
    out = _FusedGather.apply(hidden, token, torch.empty(R, H, dtype=hidden.dtype, device=dev))
    return out, prob, token, starts, rows, bufs


def token_combine(expert_out, starts, rows, prob_row, token_of_row, num_tokens):
    return _TokenCombine.apply(expert_out, starts, rows, prob_row, token_of_row, num_tokens)
