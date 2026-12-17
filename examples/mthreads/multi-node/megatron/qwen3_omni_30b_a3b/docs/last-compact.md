# Compact the last decoder block for sparse supervision

This experiment is disabled by default. It depends on the [nonempty EP4 fold](nonempty-fold.md), [local reads](local-input.md) and [route packets](route-packets.md). Earlier layers still mix all tokens. Even in the last block a supervised query can attend to an unsupervised key, so the full QKV projection and dense causal attention forward run for both modes.

## Selection and gradients

1. Read the shifted CPU labels used by the sparse language head. Queue a plan with the label object. The head checks object identity and maps each supervised position into a compact sequence-major buffer. Missing, nested or mismatched plans are errors. Only eight position layouts are cached per process.
2. Each microbatch has 16,384 rows. Retain 2,048 rows so each EP4 worker can use the existing aligned flag publication. Find a shared, contiguous gap of 7,168 time positions with no supervision in either sample. The split must be a multiple of 16. Otherwise fill unused slots with ignored rows, sort the selected indices and use dense attention backward. Reject empty supervision and batches with more than 2,048 supervised positions.
3. Compact attention outputs immediately before the output projection. Select the residual and padding mask in the same order. The final MoE, residual and final normalization are row-local under the restrictions below. Keep a separate IPC arena for this shape and save the selected BF16 fold order with each forward for backward. Synchronize the eight final-stage workers before the first compact fold in each direction to cover initialization skew. Keep the normal device timeout.
4. With dense backward, autograd inserts zeros for absent query gradients. With optional sparse backward, evaluate the leading queries with their causal prefix and the trailing queries against all keys using a bottom-right causal mask. Accumulate both contributions for overlapping keys and values. Skipped queries have zero dQ. Keys and values inside the skipped interval can have nonzero gradients. The two reductions can round differently in BF16.

## Scope and checks

Use the pinned BF16 example with TP1, PP2 (17/31), EP4, 16 devices, 8192 positions and two samples per microbatch. Use unmodified causal self-attention, no dropout, token dropping, auxiliary router losses, expert bias updates, packing, activation checkpoint of the final attention, or Python assertion removal. The hook targets decoder layer 48 only. Use fresh workers and a fresh WORK for each run.

```bash
export QWEN_EP_FANOUT=1 QWEN_COMPACT_PERMUTATION=1 QWEN_LOCAL_ROUTE_PACKETS=1
export QWEN_ROUTE_IPC=1 QWEN_SELF_ROWS=1 QWEN_SKIP_EMPTY_FOLD=1
export QWEN_LM_HEAD_CPU_POSITIONS=1 QWEN_NO_COREATTN_RECOMP=1
export QWEN_LAST_COMPACT=1 QWEN_LAST_SPARSE_BWD=0
bash launch_hosts.sh hostfile
```

For the optional attention experiment set QWEN_LAST_SPARSE_BWD=1. To restore the full layer set both LAST flags to zero on every rank and restart. Leave the input fixture and loss denominator unchanged. For 20-step screening use STEPS=20, PROFILE=0 and explicitly keep the 100-step learning-rate schedule in the training command with `--lr_decay_iters 100`. Use 100 steps without profiling for final validation.

Check LAST_JOINT and LAST_END on ranks 8 through 15. For 20 steps expect 640 forward and 640 backward calls per rank for compact attention, packet exchange, dispatch and fold. Check separate sparse counts to detect fallback. Inspect LAST_REPLAY for the first sparse microbatch on rank 8, including dK and dV inside the skipped interval. Reject failed checks, timeouts, missing ranks, OOM or allocation retries. Compare training loss, gradient norms and routing on the same hosts. Compacting the last MoE changes the set of routed rows, so aggregate routing statistics will differ. A single replay cannot certify convergence.

## Accounting

The example estimates 8,020,402,651,791,360 FLOPs per device and step. At 500 TFLOP/s the fixed-model percentage is 1604.080530358272 divided by mean step time in seconds. Also report the estimate after subtracting omitted training work. For the fixture with a gap from 16 inclusive to 7184 exclusive, subtract these amounts per device and step.

| Work excluded | Calculation | FLOPs |
|---|---|---:|
| Output, router and expert projections | 32 × 3 × 2 × 7168 × 2048 × (4096 + 128 + 8 × 3 × 768) | 63,857,573,756,928 |
| Additional query pairs in sparse backward | 32 × 2 × 4 × 4096 × sum(17 through 7184) | 27,062,052,061,184 |

The second subtraction applies only when the sparse path ran for every microbatch with this gap. For other layouts recompute the triangular pair count from the actual positions. These matrix estimates exclude padding inside kernels, auxiliary transfers and recomputation.

## 中文说明

末层仍执行完整 QKV 和因果注意力前向。通过移位后的真实标签决定保留行，压缩输出投影、残差、MoE 和最终归一化。只有两条样本都存在同一段无监督区间时才允许分段注意力反向。若位置分散则恢复完整反向。每微批须有 1 到 2,048 个监督位置。禁止辅助路由损失、专家容量截断、dropout 或跨行的后续操作。

先打开 QWEN_LAST_COMPACT，再独立评估 QWEN_LAST_SPARSE_BWD。关闭两项并重启即可回退。逐卡核验调用次数、首次同输入复算、梯度和显存。分段相加存在 BF16 舍入误差。报告同时列出固定模型分子和扣除跳过矩阵计算的结果。短测只用于筛选。
