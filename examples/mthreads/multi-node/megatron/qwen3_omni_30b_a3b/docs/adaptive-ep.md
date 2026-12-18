# Adjust EP4 expert placement between optimizer steps

## What limits speed

With top-8 routing, equal numbers of experts per device can still mean unequal numbers of rows. The busiest member of each EP group can hold up the output reduction and the following layer. This also happens during the backward pass. The relative benefit depends on both the size and the persistence of that imbalance.

## One-step prediction

The [dispatcher](../scripts/qwen_permute_reuse.py) already has 32 row counts on the CPU. Accumulate those counts over the step, including any dispatch during recomputation. At the end, gather one histogram per layer inside each four-member EP group. Undo the current step's temporary permutation in the histogram so the next plan always uses the original parameter owners.

The [planner](../scripts/qwen_balance_plan.py) considers swaps between a busiest rank and lighter ranks. Suppose the difference in load is D rows and the hot expert has g more rows than the proposed replacement. Swapping them reduces the sum of squared loads by 2g(D − g). Choose the largest positive improvement with deterministic tie breaking and exclude both slots from further swaps. Stop after four pairs in a layer, once the maximum is within 4% of the mean, or if no pair improves the objective. A cold start has no moves. There are no saved expert lists or input-specific rules.

## Ownership and synchronization

1. At the start of a step, after the DDP gradient buffer is clear, [exchange](../scripts/qwen_adaptive_ep.py) the two BF16 weight matrices for each pair. Batch all layers into one variable-length all-to-all per EP group. Every participating rank sends a small self packet, even if none of its slots move.
2. Update the logical IDs used by dispatch. Keep the placement fixed across outstanding microbatches and checkpoint replay. Routing still uses all 128 original expert scores.
3. Before DDP starts reducing gradients, finish any deferred MATE ordering, repeat the swaps for weights and accumulated BF16 main gradients, then restore the ID map. The exchanges are disjoint, so this second pass is the inverse. DDP, the optimizer and checkpoints retain the original parameter identities and sharding. The next plan is transient and can restart cold.

Move costs include two weight transfers, one gradient transfer and temporary packing buffers. Unpredictable traffic can make a stale plan slower. Keep the option off for overlapping DDP, virtual pipelines, graphs, biased projections or FP8. The tested configuration uses TP1, EP4, 32 local experts, grouped bias-free BF16 projections, AllGather dispatch and ordinary PP2. Recover an interrupted step from a complete checkpoint.

## Reproduce

The normal hostfile recipe installs adaptive balancing with expert placement. Set `QWEN_EXPERT_PLACEMENT=0` to disable both placement stages. To isolate the historical adaptive-only effect, compare with the parent revision.

```bash
bash launch_hosts.sh hostfile
```

The historical comparison used split reuse, flat Q/K backward, peer fanout and folded reduction in both arms. The placement code can run independently. Check one QWEN_ADAPTIVE_EP record per step per rank. The original and actual fields compare the layer averages of maximum / mean rows for two assignments of the **same** observed traffic. They do not measure elapsed time.

## Numerical checks

Moving experts changes which contributions are combined locally before the BF16 reduction across devices. The result can change through rounding. In two eight-device single-layer replays with synthetic skew, four routing tensors, 65 parameter gradients and 65 separate FP32 AdamW updates matched bitwise. The maximum relative L2 error across two outputs and two input gradients was 0.002419. These checks used fixed incoming gradients and two outstanding microbatches. They do not establish identical multistep training or model quality.

## Two-node results

The 16 devices reported X10000 with 81,920 MiB per device. The fixed 8,192-token audio and text recipe used global batch 512, microbatch 2, PP2 with 17 and 31 layers, and 500 TFLOP/s per GPU. Each run used 100 steps without profiling.

| Setting | Steps 6–100 s | MFU | Last 20 s | Last 20 MFU | Allocated / reserved peak GiB | Sampled peaks by host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 48.477 | 33.089% | 48.631 | 32.985% | 70.327 / 71.205 | 78,935 / 80,037 |
| Adaptive | 47.584 | 33.711% | 47.593 | 33.704% | 69.689 / 70.387 | 78,663 / 79,453 |
| Static repeat | 49.160 | 32.630% | 49.507 | 32.401% | 70.232 / 70.680 | 78,875 / 79,497 |
| Adaptive repeat | 47.518 | 33.758% | 47.539 | 33.743% | 69.805 / 70.523 | 78,571 / 79,594 |

The repeat includes an explicit bias guard and installs the hooks earlier, still before MATE. The two adaptive runs differed by 0.066 s. The slower adaptive mean beat the faster static mean by 0.894 s (1.88% higher throughput), with all 19 corresponding five-step blocks faster by at least 0.105 s each. These comparisons include the transfers. Two trials cannot characterize wider system or input variation.

All four runs completed on both hosts with no OOMs or allocator retries across 16 ranks. Both adaptive runs produced 1,600 placement records with consistent plans within each group. For steps 6–100, maximum / mean rows in the first and second pipeline stages changed from 1.208 to 1.022 and 1.159 to 1.023 in the first run. In the repeat they changed from 1.113 to 1.019 and 1.128 to 1.024.

Loss and gradient norms were finite throughout. Both adaptive runs started at loss 0.43850154. At step 7 the two adaptive losses were 0.01701686 and 0.01617361 with gradient norms 1.485100 and 0.537373. Final loss / gradient norm pairs were 0.00045375 / 0.014401 and 0.00043199 / 0.018921, compared with 0.00013268 / 0.005546 and 0.00040361 / 0.019725 in the static runs. Check downstream quality separately before enabling this option.

## 中文摘要

逐层统计上一步各专家处理的行数，在下一步临时互换同一 EP 组内少量专家的两个权重矩阵。每层最多交换四对，梯度同步前将权重和累积梯度送回原主卡。无需保存数据集相关的专家名单，负载变化快时上一步的预测也可能失准。

两轮百步达到 33.711% 和 33.758% MFU。较慢候选相对较快对照提升吞吐 1.88%。跨卡分组会改变 BF16 加法顺序，单层输出或输入梯度的最大相对 L2 误差约为 0.24%。随专家放置一起启用，长期收敛和任务精度仍需单独验证。
