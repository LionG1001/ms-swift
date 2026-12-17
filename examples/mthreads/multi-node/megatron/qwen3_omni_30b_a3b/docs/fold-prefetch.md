# Prefetch the local expert contributions in EP4 fold

每个原始 token 可以由本卡的零到八个专家处理。原来的线程块一次读取一行，取到映射后才发起下一次读。新路径把 256 个线程分成四组，每组负责一行，先发起前三个有效槽位的读，再按原顺序累加。空行、稀疏行和长尾行都用同一条路径。

## Schedule

The source phase of #10 is the only modified phase. Four 64-thread groups share a block. Each group covers four segments of 64 vectors, consuming all 2048 BF16 elements exactly once per valid row. The first three mapped slots are prefetched when nonnegative. Remaining entries use ordinary reads. The compact map initializes unused slots to −1. The original ordering of FP32 additions and the final BF16 conversion are unchanged. An empty row still writes zeros. The first eight threads of each group also write the corresponding probability gradients when requested.

The kernel uses 960 blocks. No new event, peer buffer, collective or routing plan is needed. The calibrated cross-rank BF16 reduction and the publish/consume protocol stay unchanged. Different inputs and devices can change whether the extra register use pays off.

## Control and rollback

Compile with the normal launcher. Set QWEN_EP_FOLD_PREFETCH to zero to restore the original kernel. The standalone branch defaults to zero. This path needs the local route and fold prerequisites in #9 and #10. Confirm fold calibration and forward/backward counts on every rank.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=2 python3 -B -m unittest discover -s tests
QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1 QWEN_EP_FANOUT=1 QWEN_EP_FOLD_PREFETCH=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```

The CPU test checks row and vector coverage including the final partial grid. Both switch values compiled for mp_31. Two independent eight-card runs swept subgroup size, lookahead and block count in opposite orders. Each compared BF16 output words with and without the probability path and also checked packed probability gradients, including rows with 0–8 matches. The median of the slowest device per sample was 1.6390/1.6346 ms for the selected combination. Repeated original kernels took about 1.69 ms.

## Integrated screening

Two 8-device nodes ran in control, prefetch, prefetch, control order. The jobs integrated #6, #7, #9–12, #14 and #16–22 on the PR5 example, with TE expert forward, synchronous state paging, BF16, TP1, PP2 (17/31), EP4, sequence length 8192, MBS2, GBS512 and profiling disabled. Each trial used the first 20 steps of the same 100-step schedule. The source pair in each comparison differed only in the local collection kernel. The screening package selected it directly. This branch selects it at compile time via the recipe.

| Steps 6–20 | Control s | Prefetch s | Faster steps | Five-step block savings in s |
|---|---:|---:|---:|---|
| First pair | 45.55703 | 45.36774 | 15/15 | 0.1918, 0.1719, 0.2042 |
| Reverse order | 45.51451 | 45.35078 | 14/15 | 0.1146, 0.1610, 0.2156 |

Even comparing the faster control against the slower prefetch trial, the mean fell by 0.14677 s, with 13 of 15 steps faster. All runs completed on all 16 ranks with zero OOM or allocation retries. First-step loss was 0.43850154 and routing summaries matched. First-step gradient norms were 6.086313, 6.086341, 6.086011 and 6.086174 in launch order. These short runs do not establish convergence. The separate step 7 outlier documented in #22 remains relevant to the integrated configuration.
