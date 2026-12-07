"""Bound the 'expert-tensor-parallel' structure before building it.

Skill rule (search-tree 6.1): no paper rejections, and a new structure must pass the bound gate
with numbers. This is the bound for a structure that changes OWNERSHIP: instead of each rank
owning 32 whole experts (EP4) and moving tokens between ranks, every rank owns a 1/4 slice of
the ffn dimension of ALL 128 experts (expert-tensor-parallel, ETP=4), and tokens never leave
the rank. What moves per step changes from "all tokens, every layer, both directions" to
"one all-reduce of the fc2 output per layer, in-place" plus the parameter gradient, which is
already all-reduced by DDP.

Current structure (EP4, measured): per MoE layer per micro-batch, AllGather of the routing map
and hidden states across the 4 EP ranks (2 MB -> 8 MB, 105 us transport, p50 1165 us with wait),
then the expert GEMMs on 4x the tokens (only ~1/4 of which hit local experts), then a
ReduceScatter of the output (8 MB, p50 1341 us). The host sync for m_splits costs 5.5 ms of GPU
idle per layer. Per step on the bottleneck stage: collectives ~8.7 s of device time, ~5.5 s idle.

Proposed structure (ETP4): every rank runs all 128 experts on its own 8192 tokens (1/4 of the
ffn width each: 192 instead of 768), so the GEMM is one grouped GEMM with 128 equal groups of
~8192*8/128 = 512 rows -- or, because the weights are then [128, 192, 2048] and the tokens per
expert are dynamic, still a grouped GEMM, but with the SAME m_splits problem... unless the
router is made dense: with 8192 tokens x top-8 = 65536 (token, expert) pairs and 128 experts,
a dense batched GEMM over all experts with capacity padding is now only 128 x 512 = 65536 rows,
i.e. the padding waste is small. Then m_splits is a static [512]*128 and there is no host sync.

Costs that must be counted:
  - compute: every rank now does 128 experts x 1/4 ffn = same total expert FLOPs as EP4 on 4x
    fewer tokens... EP4 processes 4x tokens (allgather) x 32 experts; ETP4 processes 1x tokens
    x 128 experts x 1/4 width. FLOPs per rank are identical (the top-8 density is the same).
  - padding waste: with capacity 512 + slack, ~10-20% extra rows.
  - communication: one all-reduce per layer of the fc2 output (8192 x 2048 bf16 = 32 MB) across
    the 4 EP ranks, node-internal, instead of AG + RS of the same size. All-reduce = 2x the
    bytes of a reduce-scatter, but it overlaps with nothing either way. Net: ~same bytes, but
    it can be fused with the residual add and needs no m_splits.
  - memory: weights per rank are the same total (1/4 of 128 experts' ffn).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deps_src"))
os.environ.setdefault("S5000_SUPERVISED_TOKENS", "907")
import flops_mbu as f  # noqa: E402

shape = f.OmniShape()
T = 8192
E = shape.num_experts
topk = shape.num_experts_per_tok
H = shape.hidden_size
FFN = shape.moe_intermediate_size
pairs = T * topk
mean_rows = pairs / E
print(f"tokens/layer/micro-batch {T}, experts {E}, top-{topk} -> {pairs} pairs, mean {mean_rows:.0f} rows/expert")

# measured on this fixture: max/mean ~ 7.9 per rank over 32 local experts (EP4). Over 128
# experts the max is the same expert, so max/mean over 128 is ~7.9 * 32/128... no: the max
# expert's count does not depend on how many experts a rank owns. With 128 experts the mean
# is 512 and the hottest expert was measured at ~7.9 x 512 (EP4 stage 0) -> ~4045 rows.
hottest = 7.9 * mean_rows
for cap in (512, 1024, 2048, 4096):
    waste = cap * E / pairs - 1
    print(f"  capacity {cap:5d}: padded rows {cap * E:7d}  waste {100 * waste:5.1f}%")

# FLOPs per rank per layer per micro-batch, both structures
ep4_flops = 3 * (T * 4) * (2 * 3 * H * FFN) * (topk / E) * 32       # 4x tokens, 32 experts
etp4_flops = 3 * (T * 1) * (2 * 3 * H * (FFN // 4)) * (topk / E) * 128
print(f"expert FLOPs per rank per layer: EP4 {ep4_flops / 1e9:.1f} GFLOP, ETP4 {etp4_flops / 1e9:.1f} GFLOF")
cap = 1024
etp4_padded = 3 * (cap * 128) * (2 * 3 * H * (FFN // 4))
print(f"ETP4 with capacity {cap}: {etp4_padded / 1e9:.1f} GFLOP ({etp4_padded / etp4_flops:.2f}x)")

# communication per layer per micro-batch
ag = 4 * T * H * 2      # allgather out: 4x tokens x hidden, bf16
rs = 4 * T * H * 2
ar = 2 * (4 - 1) / 4 * T * H * 2   # ring all-reduce bus traffic per rank, on 1x tokens
print(f"comm bytes per rank per layer: EP4 AG {ag / 1e6:.0f} MB + RS {rs / 1e6:.0f} MB = {(ag + rs) / 1e6:.0f} MB; "
      f"ETP4 all-reduce {ar / 1e6:.0f} MB")
