"""Fused padded-MoE dispatch: one Triton kernel for the gather and the row tables.

Why a kernel: the torch-op version of the padded dispatch costs 2.1-2.6 ms of *host* time per layer
in the 2-node runs while the same code costs 0.36 ms on an idle GPU. The difference is a chain of
~10 small tensor ops whose allocations and launches the host issues while the GPU queue is deep,
and that host time sits on the critical path: measured, it is the 4.6 s by which the padded runs
trail the baseline (r177 88.2 s vs r178 83.6 s).

Design (two launches, both fully on device, no host read):
  1. `rank_in_expert`: for every (token, expert) pair, its 0-based position among the tokens routed
     to that expert. One program per expert scans the token axis and keeps a running count, so
     this is a single pass over [T, E] and no O(block^2) broadcast is needed.
  2. `gather_rows`: one program per token row. For each expert the token is routed to, it writes
     the row index and the probability into the row tables and copies the hidden row into the
     padded buffer. Pairs past the expert's capacity are dropped (never written out of block).

The output layout matches the torch version, so `combine` (scaled scatter-add) is unchanged.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rank_in_expert_kernel(
    map_ptr,          # [T, E] int8 (0/1)
    rank_ptr,         # [T, E] int32 output: position of this pair within its expert
    cum_ptr,          # [T, E] int32 output: running count up to and including this token
    T, E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    e = tl.program_id(0)
    running = tl.zeros((), dtype=tl.int32)
    for t0 in tl.range(0, T, BLOCK_T):
        offs = t0 + tl.arange(0, BLOCK_T)
        m = tl.load(map_ptr + offs * E + e, mask=offs < T, other=0).to(tl.int32)
        c = tl.cumsum(m, axis=0)
        tl.store(cum_ptr + offs * E + e, running + c, mask=offs < T)
        tl.store(rank_ptr + offs * E + e, running + c - m, mask=offs < T)
        running += tl.sum(m, axis=0)


@triton.jit
def _gather_rows_kernel(
    map_ptr, rank_ptr, probs_ptr, hidden_ptr,
    out_ptr, token_ptr, prob_ptr,
    caps_ptr, offsets_ptr, counts_ptr,
    E: tl.constexpr, H: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)
    offs_e = tl.arange(0, BLOCK_E)
    m = tl.load(map_ptr + t * E + offs_e, mask=offs_e < E, other=0).to(tl.int32)
    r = tl.load(rank_ptr + t * E + offs_e, mask=offs_e < E, other=0)
    cap = tl.load(caps_ptr + offs_e, mask=offs_e < E, other=0)
    cnt = tl.load(counts_ptr + offs_e, mask=offs_e < E, other=0)
    start = tl.load(offsets_ptr + offs_e, mask=offs_e < E, other=0)
    keep = (m != 0) & (r < cap) & (r < cnt)
    slot = start + r
    p = tl.load(probs_ptr + t * E + offs_e, mask=offs_e < E, other=0.0)
    tl.store(token_ptr + slot, t.to(torch.int64) if False else t + 0 * slot, mask=keep)
    tl.store(prob_ptr + slot, p, mask=keep)
    row = tl.load(hidden_ptr + t * H + offs_h, mask=offs_h < H, other=0.0)
    if h0 == 0:
        pass
    tl.store(out_ptr + slot[:, None] * H + offs_h[None, :], row[None, :],
             mask=keep[:, None] & (offs_h < H)[None, :])
