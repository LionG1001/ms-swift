# Use MATE for contiguous BF16 expert forward projections

The optional forward path uses the same contiguous expert storage that the input-gradient kernel consumes. The two projections have different input and output widths. Both have 32 local experts and a variable number of rows per expert.

## Layout and dispatch

Let `n[e]` be the number of tokens for expert slot `e`. The activation rows for this slot begin at the sum of all earlier counts. Transformer Engine (TE) passes a list of slices in that order. When the weight slices are adjacent in the same order, the adapter can make two views without copying either input.

| Operand | FC1 | FC2 |
| --- | --- | --- |
| Input | sum(n) × 2048 | sum(n) × 768 |
| Weight | 32 × 1536 × 2048 | 32 × 2048 × 768 |
| Output | sum(n) × 1536 | sum(n) × 2048 |

Each group computes X times W transposed. MATE consumes the INT32 row counts and writes directly into TE's single output buffer. The adapter returns the usual unused auxiliary entries and preserves TE's autograd function. It records the MUSA context for the existing input-gradient path. No expert IDs, weights or gradient destinations are reassigned here.

The pinned TE call must be a BF16 TN forward with no output quantizer, bias, GELU, alternative output type or accumulation. The checks also require a nonempty total, the expected row sizes, common backing storage and consecutive offsets within each list. Zero-row experts can occur inside a nonempty batch. Unsupported layouts use TE. The change is independent of sequence contents and token distribution.

## Enable and roll back

The hostfile launcher uses the corrected logical-order TE path by default. Follow [the example](../README.md) to configure both nodes. Run each command with a fresh work directory.

```bash
bash launch_hosts.sh --check hostfile
bash launch_hosts.sh hostfile
# Experimental comparison on the same model, data and settings
QWEN_EXPERT_FORWARD=mate bash launch_hosts.sh hostfile
```

The MATE backend requires EP4 peer exchange. Only projections selected by the physical layout adapter can use it. The gradient hook delegates all forward calls to that adapter. Unsupported MATE views fall back to TE with logical-order inputs and output slices. Keep TE for numerical validation. Switching backend requires a restart and needs no checkpoint conversion.

Check each rank's `QWEN_PHYSICAL_EP` counters. With TE, `logical_forward == weight_views > 0`. With MATE, check equal positive `forward_fc1` and `forward_fc2` and verify their sum plus `logical_forward` equals `weight_views`. Missing counters count as zero.

## Measurement scope

These historical measurements used #12 at f101fec. The paired runs used an integrated PR5-derived tree with #6, #7, #9, #10, #11 and the original #12, plus a frozen vision placeholder, overlapped state paging, batch-first rotary storage and early construction of the expert permutation. The integration reuses #6's device counts for forward through the same split helper as backward. This branch uploads the counts directly when used alone. The table measures the change on that integrated tree. Checking out this branch alone does not reproduce the full stack.

Both runs used two eight-device MUSA hosts with the same 4.3.8 user driver, EP4, PP2 with 17/31 decoder layers, BF16, sequence length 8192, microbatch 2, global batch 512 and no profiler. Each step uses 8,020,402,651,791,360 reference FLOPs per device. MFU is total reference work divided by elapsed time and 500 TFLOP/s per device.

| Forward | Steps 6–100, s | MFU | Steps 81–100, s | MFU | All 100 MFU | Sampled peak, MiB by host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TE | 46.091496 | 34.8021% | 46.104480 | 34.7923% | 34.2344% | 78,693 / 79,321 |
| MATE | 45.535923 | 35.2267% | 45.553987 | 35.2127% | 34.6395% | 78,629 / 79,674 |

All 16 ranks completed all 100 steps on each run with zero allocator retries and OOMs. The first stage recorded 51,200 calls per projection per rank, the second 92,800. The candidate saved 0.555573 s per step, improving steady throughput by 1.2201%. Each of 19 corresponding five-step intervals was faster. These are intervals from one pair of runs. They do not measure variation across independent restarts.

## Numerical checks and limits

A synthetic full-layer replay with two microbatches matched four routing tensors, 69 outputs and gradients, and 65 AdamW updates bitwise. Its timing varied across the two hosts. A separate replay used traced counts and synthetic BF16 operands. The maximum projection relative L2 error was 3.60e-6. Each of two EP4 groups per stage improved in 34/34 first-stage and 62/62 second-stage paired samples.

The integrated runs had identical learning rates and finite loss and gradient norms throughout. They were **not numerically identical**.

| Step | TE loss | MATE loss | TE gradient norm | MATE gradient norm |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.44077703 | 0.43973064 | 8.25518608 | 5.96289635 |
| 7 | 0.01889843 | 0.05165166 | 3.21415639 | 9.99921513 |
| 100 | 0.00037978 | 0.00032007 | 0.01656827 | 0.01341785 |

Step 7 had the largest absolute differences in both metrics. The runs use the original physical ordering, which already showed projection differences on identical inputs. These measurements cannot isolate the source of the trajectory divergence or establish convergence or task quality. A real-input comparison against the corrected logical-order path is still required for accuracy-sensitive use.

## 中文摘要

当 32 个本地专家的权重、输入分段均按相同顺序连续存放时，直接用 MATE 变长分组矩阵乘写入原输出缓冲，省去重新排列和额外拷贝。不满足条件时回到 TE。默认使用修复后的 TE 逻辑顺序前向。

原版 #12 和其他候选组成的集成环境中，第 6–100 步从 46.0915 秒降至 45.5359 秒，MFU 从 34.8021% 提升到 35.2267%。两组各跑了一次百步。第 7 步梯度范数差异明显，不能据此认定精度等价。验证 #12 的逻辑顺序修复时须保留默认 TE 后端，核对每个使用该布局的 rank 上逻辑顺序前向次数与权重视图次数相等且大于零。

## Optional replay of short expert projections

This experiment concerns the BF16 expert MLP only. Attention still runs through the existing FlashAttention backend. The default remains logical-order TE. On the validated 32-expert physical layout, MATE can run both forward projections with a single grouped kernel per projection. Its BF16 results can differ from those of TE, even for identical input tensors.

Enable the correction and check the first 128 eligible projections on each rank with the hostfile launcher.

```bash
QWEN_EXPERT_FORWARD=mate QWEN_TE_SMALL_EXPERTS=1 QWEN_CHECK_SMALL_EXPERTS=128 \
    bash launch_hosts.sh hostfile
```

1. Run the existing MATE projection with the original physical splits. Keep every expert in its original output interval, including empty segments.
2. Select the nonempty intervals of at most 256 rows, in reverse physical order. This matches the reference's logical order. Run one TE grouped call into just those output slices. No full-size temporary result is needed for correction. If there are no short experts, skip the extra call.
3. If only one interval qualifies, a one-entry call can give different BF16 results. Submit the same input and weight twice with separate destinations. Discard the second output, which occupies at most 1 MiB at width 2048. The second computation does not participate in autograd.
4. During an optional check, run full logical-order TE on the same inputs into a temporary buffer. Compare all BF16 bit patterns and raise on the first difference. Look for `QWEN_SMALL_CHECK` on every rank. At shutdown check the projection counts, `small_calls`, `small_experts`, `singleton` and `checked`. A check limit above the number of eligible calls cannot produce the completion line.

The threshold is empirical. With 64 recorded distributions of rows per expert and random BF16 data on each of two devices, the largest differing expert had 158 rows for FC1 and 96 rows for FC2. The singleton case failed for two distributions when the extra output was omitted. Adding 96 distributions with one short expert per device extended the FC1 maximum to 160 rows. With replay, all 640 full projections matched TE bit for bit across the two devices. These observations do not establish an invariant of either library. Recheck the target device, drivers, layouts and data before use.

With checks disabled, the hot path does not compare against the full TE output. Set `QWEN_CHECK_SMALL_EXPERTS=0` to disable checks after validation. To restore TE, set `QWEN_EXPERT_FORWARD=te`, `QWEN_TE_SMALL_EXPERTS=0` and `QWEN_CHECK_SMALL_EXPERTS=0`. The MATE backward path and the layout guards are unchanged.

### 小专家重算

默认保持 TE 逻辑顺序前向。实验路径先用 MATE 完成整组投影，再用 TE 按逻辑顺序覆盖 1–256 行的小专家结果。只有一个小专家时，增加一份独立的临时输出以保持分组调用。阈值来自当前设备、库版本和形状的回放，不能保证其他环境逐位等价。开启检查后，每个 rank 的前若干次命中都会与相同输入的完整 TE 输出逐位比较，发现差异即报错。关闭检查后不会逐次核对。反向计算和注意力路径保持不变。

### Integrated BF16 screening

The experiments used the integrated Omni package through #22. The change here is isolated on the #14 merge. Group A ran the inline implementation with a mismatch counter. Group B ran the extracted helper in this branch with fail-fast verification. Both used two hosts, 16 accelerators, TP1, EP4, PP2 (17/31), MBS2, GBS512 and 8192 tokens. Each test ran 20 steps on the 100-step learning-rate schedule with the profiler off. The figures use steps 6–20 and the project Omni FLOP estimate at 500 TFLOP/s per device.

| Pair | TE s/step | With replay s/step | TE MFU | With replay MFU | Faster steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 45.45306 | 44.89627 | 35.29093% | 35.72859% | 15/15 |
| B | 44.80593 | 44.21840 | 35.80063% | 36.27631% | 15/15 |

On pair B, MATE alone reached 36.37141% but differed from TE on 124 of 128 FC1 and 100 of 128 FC2 same-input probes. Its first loss changed from 0.43760991 to 0.43630764. With replay, each pair matched its reference's first loss and aggregate expert load figures. All 4096 same-input comparisons passed across both pairs. First-step gradient norms differed by up to 0.000120. There were no OOMs or allocator retries. The probes cover an early sample only. Later loss and gradient trajectories differ. This screening does not establish convergence or replace a final 100-step evaluation.
