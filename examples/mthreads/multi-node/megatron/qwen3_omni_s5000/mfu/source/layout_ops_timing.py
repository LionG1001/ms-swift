"""One call per op of the MoE layout build, timed by wall clock with a synchronisation, printed
as it goes: finds the multi-second kernels before anything is built on them.

    python3 layout_ops_timing.py
"""
import time

import torch
import torch_musa  # noqa: F401

dev = torch.device("musa:0")
T, TOPK, E_TOTAL, G, ALIGN = 32768, 8, 128, 32, 128
M_CAP = 81920
N = T * TOPK


def once(name, fn):
    try:
        torch.musa.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        flag = "   <<<<<<<<<< SLOW" if dt > 5 else ""
        print(f"{name:78s} {dt:9.2f} ms{flag}", flush=True)
        return out
    except Exception as exc:
        print(f"{name:78s} FAILED {repr(exc)[:140]}", flush=True)
        return None


torch.manual_seed(0)
logits = torch.randn(T, E_TOTAL, device=dev)
idx = logits.topk(TOPK, dim=1).indices
rm = torch.zeros(T, E_TOTAL, dtype=torch.bool, device=dev).scatter_(1, idx, True)
rm32 = once("routing_map.to(int32)", lambda: rm.to(torch.int32))
ids = once("topk(TOPK) on [T,128] int32", lambda: rm32.topk(TOPK, dim=1).indices)
key = once("where(ids<G, ids, G).to(int64).view(-1)", lambda: torch.where(ids < G, ids, G).to(torch.int64).reshape(-1))
order = once("argsort stable, int64 keys", lambda: torch.argsort(key, stable=True))
order32 = once("argsort stable, int32 keys", lambda: torch.argsort(key.to(torch.int32), stable=True))
ks = once("key_sorted = key[order]", lambda: key[order])
once("scatter_add_ counts over SORTED keys", lambda: torch.zeros(G + 1, dtype=torch.int64, device=dev).scatter_add_(0, ks, torch.ones_like(ks)))
counts = once("scatter_add_ counts over UNSORTED keys", lambda: torch.zeros(G + 1, dtype=torch.int64, device=dev).scatter_add_(0, key, torch.ones_like(key)))
aligned = once("aligned = ceil(counts/128)*128", lambda: (counts + ALIGN - 1) // ALIGN * ALIGN)
offs = once("cumsum(aligned) - aligned", lambda: torch.cumsum(aligned, 0) - aligned)
start = once("cumsum(counts) - counts", lambda: torch.cumsum(counts, 0) - counts)
arange = torch.arange(N, device=dev)
once("gather offs[ks]", lambda: offs[ks])
once("gather start[ks]", lambda: start[ks])
pos_all = once("pos_all = offs[ks] + arange - start[ks]", lambda: offs[ks] + arange - start[ks])
valid = once("valid = ks < G", lambda: ks < G)
rank = once("rank = arange - start[ks]", lambda: arange - start[ks])
pos_scratch = once("pos_scratch = where(valid, pos_all, M_CAP + rank)", lambda: torch.where(valid, pos_all, M_CAP + rank))
pos_scr32 = once("pos_scratch.to(int32)", lambda: pos_scratch.to(torch.int32))
order_i32 = once("order.to(int32)", lambda: order.to(torch.int32))
tab = torch.full((M_CAP + N,), -1, dtype=torch.int32, device=dev)
once("index_copy_ int32 table, int64 index, int32 values (distinct dest)", lambda: tab.index_copy_(0, pos_scratch, order_i32))
once("index_copy_ int32 table, int32 index, int32 values (distinct dest)", lambda: tab.index_copy_(0, pos_scr32, order_i32))
tab64 = torch.full((M_CAP + N,), -1, dtype=torch.int64, device=dev)
once("index_copy_ int64 table, int64 index, int64 values (distinct dest)", lambda: tab64.index_copy_(0, pos_scratch, order))
once("index_copy_ into a prefix VIEW tab[:M_CAP+100]", lambda: tab[:M_CAP + 100].index_copy_(0, pos_scr32.clamp_max(M_CAP + 99), order_i32))
once("index_put_((pos,), order) int32", lambda: tab.index_put_((pos_scr32,), order_i32))
once("scatter_(0, pos, order) int32", lambda: tab.scatter_(0, pos_scr32, order_i32))
once("index_copy_ first 86016 entries only", lambda: tab[:M_CAP + 4096].index_copy_(0, pos_scr32[:M_CAP + 4096].clamp_max(M_CAP + 4095), order_i32[:M_CAP + 4096]))
midx = torch.full((M_CAP + N,), -1, dtype=torch.int32, device=dev)
once("m_idx.index_copy_(0, pos_scratch, key_sorted.to(int32))", lambda: midx.index_copy_(0, pos_scratch, ks.to(torch.int32)))
pos_in = once("pos_in = where(valid, pos_all, M_CAP-1)", lambda: torch.where(valid, pos_all, torch.full_like(pos_all, M_CAP - 1)))
pc = torch.empty(N, dtype=torch.int64, device=dev)
once("pos_cand.index_copy_(0, order, pos_in) int64", lambda: pc.index_copy_(0, order, pos_in))
once("pos_cand = empty(int32).index_copy_(0, order_i32, pos_in.to(int32))", lambda: torch.empty(N, dtype=torch.int32, device=dev).index_copy_(0, order_i32, pos_in.to(torch.int32)))
once("(key < G).to(bf16)", lambda: (key < G).to(torch.bfloat16))
tok = once("tok = (arange // TOPK).to(int32)", lambda: (arange // TOPK).to(torch.int32))
hid = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)
once("hidden.index_select(0, tok[src]) (gather 81920 rows)", lambda: hid.index_select(0, tok[tab[:M_CAP].clamp_min(0)].long()))
once("topk over one-hot bool via nonzero-free alt: rm.to(int32).argmax? (skip)", lambda: None)
once("probs.gather(1, ids) [T,8]", lambda: torch.randn(T, E_TOTAL, device=dev, dtype=torch.bfloat16).gather(1, ids.long()))
