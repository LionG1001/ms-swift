# Send expert counts before publishing hidden states

先完成专家行数的小块回传，再让 CPU 准备分段信息。隐藏态发布和行映射生成仍在两条流上执行。此改动独立于模型权重与具体样本。

## Motivation

In a complete BF16 run, the last stage had about 0.28 seconds per step of GPU gaps between mapping completion and the next peer wait on rank 8. The host needs the row count for allocation and TE requires the split list. When a peer kernel occupies the device early, even the small count reduction can delay that handoff.

## Schedule

This change extends #16. A program reads up to 64 token masks across 32 local experts. All sums of Boolean entries are exact in FP32 and are converted to INT32 before the prefix scan. The count copy and existing split conversion finish before a device event. The current stream waits for this event and publishes the rows. The auxiliary stream builds the map using the same tile counts. The consumer still waits for map completion. The initial layout probe uses the original path.

For integration with #12, address the count destination using the physical expert column. Retain logical totals for adaptive traffic and physical splits for MATE. The input mask, token order, probability payloads, GEMMs and reduction order stay unchanged.

## Validation

Run from the Omni directory after following the host setup. Use distinct work directories for the two trials. Set QWEN_COUNTS_FIRST to zero for the control. The switch is off by default.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=2 python3 -B -m unittest discover -s tests
QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1 QWEN_EP_FANOUT=1 QWEN_EARLY_MAP=1 QWEN_COUNTS_FIRST=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```

The CPU interpreter checks partial and complete tiles, all 32 columns and a guard region after the output. The integrated 16-device comparison held #6, #7, #9–12, #14 and #16–20 constant. Both trials kept TE forward, profiling off, PP 17/31, EP4, MBS2, GBS512, sequence length 8192 and the first 20 steps of the 100-step schedule. Steps 6–20 improved from 46.01874 to 45.78395 seconds (34.8571% to 35.0359% at 500 TFLOP/s per device). All 15 steps were faster. First-step loss was 0.43850154 for both runs and routing summaries matched. First-step gradient norms were 6.086359 and 6.086164. No retries or OOMs occurred. This short run cannot establish convergence.

On a separate S5000 pair under the same schedule and TE configuration, the corresponding control and treatment took 45.30828 and 45.05428 seconds per step (35.4037% and 35.6033%). All 15 comparisons improved again. First-step routing summaries and loss (0.43760991) matched, with gradient norms 5.862655 and 5.862941. Peak sampled memory with the change was 78524 and 79250 MiB. Both pairs used synchronous optimizer state paging for this comparison.
