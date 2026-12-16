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

The option defaults to zero. Start from the two-node setup in [the example](../README.md). Keep the existing MATE gradient adapter installed. The following commands exercise this branch on the original physical-order implementation of #12. Choose a fresh work directory for each run.

```bash
export PROFILE=0 STEPS=100 GLOBAL_BATCH=512 MICRO_BATCH=2 DEVICE_TFLOPS=500
export QWEN_COMPACT_PERMUTATION=1 QWEN_LOCAL_ROUTE_PACKETS=1
export QWEN_EP_FANOUT=1 QWEN_PHYSICAL_EP=1
export QWEN_MATE_WGRAD=1 QWEN_MATE_DGRAD=1
export QWEN_MATE_FORWARD=0
bash launch_hosts.sh --check hostfile
bash launch_hosts.sh hostfile
# In a new run directory, with the same data, model and environment
export QWEN_MATE_FORWARD=1
bash launch_hosts.sh hostfile
```

Check the per-rank `QWEN_MATE_GRADS` counters. Both `forward_fc1` and `forward_fc2` must be positive and equal. Layers with reversed or disjoint slices still call TE. Set `QWEN_MATE_FORWARD=0` and restart to restore the TE forward path. This requires no checkpoint conversion.

**Interaction with the logical-order correction for #12.** The MATE branch returns before the TE call that restores logical order. For that correction, keep `QWEN_MATE_FORWARD=0`, use the corrected physical-layout adapter and check `logical_forward == weight_views > 0`. Turning off MATE forward alone on the original #12 revision does not install the correction. Keep this option disabled for exact-order validation.

## Measurement scope

The isolated branch targets #12 at f101fec. The paired runs used an integrated PR5-derived tree with #6, #7, #9, #10, #11 and the original #12, plus a frozen vision placeholder, overlapped state paging, batch-first rotary storage and early construction of the expert permutation. The integration reuses #6's device counts for forward through the same split helper as backward. This branch uploads the counts directly when used alone. The table measures the change on that integrated tree. Checking out this branch alone does not reproduce the full stack.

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

当 32 个本地专家的权重、输入分段均按相同顺序连续存放时，直接用 MATE 变长分组矩阵乘写入原输出缓冲，省去重新排列和额外拷贝。不满足条件时回到 TE。开关默认关闭。

原版 #12 和其他候选组成的集成环境中，第 6–100 步从 46.0915 秒降至 45.5359 秒，MFU 从 34.8021% 提升到 35.2267%。两组各跑了一次百步。第 7 步梯度范数差异明显，不能据此认定精度等价。验证 #12 的逻辑顺序修复时须关闭此开关，核对每个使用该布局的 rank 上逻辑顺序前向次数与权重视图次数相等且大于零。
