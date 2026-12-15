# Fuse expert row restoration and EP4 ReduceScatter on MUSA

## Critical path

After the expert MLP, each rank unpermutes and sums all contributions from its local experts into a 65,536 × 2,048 BF16 buffer. Native ReduceScatter reads the resulting 256 MiB and returns 64 MiB to each source. The input-gradient path performs the same pair of operations and also restores the probability gradient.

The optional `QWEN_EP_FOLD` path changes the destination of the local sum. It uses the [fanout](ep-fanout.md) IPC connections and the current compact expert index. No extra collective is needed for each layer. BF16 values travel between devices without quantization. The token and expert counts come from the live dispatcher.

## Row layout and synchronization

A block in the [collect kernel](../scripts/qwen_ep_fanout.mu) sums the zero to eight selected rows in expert-column order. It accumulates in FP32 and rounds once to BF16, including an explicit zero for a token with no local expert. Where present, the separate probability gradient is gathered in slot order and expanded with the existing mask kernel.

The sender and receiver compute the same address from the source lane, destination lane and row. The diagonal stays local. Off-diagonal rows use their number modulo 16.

| Bands | Writer | Reader |
| --- | --- | --- |
| 0–5 | Push to the destination's slot for this source | Local |
| 6–11 | Write a stripe in a passive arena of the other four-card group | Read that stripe from the relay |
| 12–15 | Keep a local stripe for this destination | Pull from the source |

The 12 directed off-diagonal pairs each own 1,536 rows on each relay. The relay lane rotates every 16 rows. The four direct blocks consume 256 MiB and the relay area uses 72 MiB per device. This adds 328 MiB to the fanout arena, outside PyTorch's allocator. The two groups can progress independently. The first phase finishes before any of the group's four readers starts the final sum. The existing generation counters prevent overwrites until all readers have finished.

## Preserving the sum order

BF16 addition depends on the reduction order. With the pinned MCCL ring, a row's owner contributes last and different rows can use different orders. [At startup](../scripts/qwen_ep_fanout.py) a private CPU generator produces four different 2,048-column probes without touching the training RNG. A native ReduceScatter runs on the full message shape. Every element of each row must match exactly one of the three possible first pairs followed by the remaining peer and the destination. The result is encoded as four two-bit lane numbers in one byte per row.

If any group member observes an ambiguous row or an unsupported result, all four retain native reduction. This assumes a stable collective algorithm and message geometry across steps. The final kernel follows the calibrated chain, rounding after each BF16 addition. This is separate from the FP32 accumulation over local experts. An independent random-input test deliberately using BF16 for the local sum instead changed 41,993,209 output elements across eight ranks.

## Run and verify

The switch defaults to zero and requires the same hardware and layout as fanout. Use the same two-host fixture and two fresh trials. If #6 and #7 are present, enable their switches in both arms to reproduce the timing comparison.

```bash
python -B -m unittest discover -s tests -v
export PROFILE=0 STEPS=100 GLOBAL_BATCH=512 MICRO_BATCH=2 DEVICE_TFLOPS=500
export QWEN_COMPACT_PERMUTATION=1 QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_EP_FANOUT=1
export QWEN_FIRST_STAGE_LAYERS=17 QWEN_LAST_STAGE_LAYERS=31
export QWEN_MATE_REUSE_SPLITS=1 QWEN_FLAT_QK_BACKWARD=1
QWEN_EP_FOLD=0 bash launch_hosts.sh hostfile
QWEN_EP_FOLD=1 bash launch_hosts.sh hostfile
```

Verify that all ranks logged `calibrated=True` and check the final forward and backward counts. A negative calibration keeps fanout active with native reductions. Set `QWEN_EP_FOLD=0` to disable the new path and its extra allocation.

## Isolated measurements

The eight-rank screen measured row restoration, input-gradient reduction and score-gradient unpacking. The native visits took 2.938–2.943 ms. The 6/6/4 split took 1.763 ms at P50 and 1.787 ms at P95. A 5/6/5 split gave 1.722 ms and 2.121 ms respectively. The implementation uses 6/6/4 for its lower tail latency.

Two independent eight-card hosts then exercised the full MoE layer with different synthetic inputs, two outstanding microbatches, and both fanout and native references. Only the outer two-node world and non-member Gloo group were simulated. A enabled fanout with native reductions and B enabled both optimizations. The orders were ABBABAAB and BAABABBA. After three warmups each visit measured twelve iterations, taking the slowest of eight ranks per iteration. Median times ranged from 49.294 to 50.165 ms for A and from 45.745 to 47.062 ms for B. Both matched the original native path bitwise on four router tensors, 69 output and gradient tensors, and 65 separate FP32 AdamW updates.

## End-to-end results

The comparison uses the PR5 baseline with #6, #7 and #9 enabled in the same two-node BF16 training recipe. The monitor reported X10000 with 81,920 MiB per card. The denominator was fixed at 500 TFLOP/s per card. The table includes both earlier fanout controls and both independent runs with the new reduction. All jobs used 100 steps and no profiler.

| Setting | Steps 6–100 s | MFU | Last 20 s | Last 20 MFU | Allocated / reserved peak GiB | Sampled peaks by host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native reduction | 50.165 | 31.976% | 50.284 | 31.901% | 70.130 / 70.775 | 78,190 / 79,231 |
| Native repeat | 50.644 | 31.674% | 50.852 | 31.544% | 70.204 / 70.775 | 78,451 / 79,231 |
| Fused reduction | 48.477 | 33.089% | 48.631 | 32.985% | 70.327 / 71.205 | 78,935 / 80,037 |
| Fused repeat | 49.160 | 32.630% | 49.507 | 32.401% | 70.232 / 70.680 | 78,875 / 79,497 |

The fused means differed by 0.683 s. The slower fused run still beat the faster native run by 1.005 s per step, a 2.04% throughput improvement. Across those two runs all 19 corresponding five-step blocks improved, by at least 0.755 s each. There are two runs per setting, so the comparison cannot characterize all machine or data variation. An intervening experiment used adaptive expert placement. That option was absent from both fused runs above.

The launchers completed successfully on both nodes. All 16 ranks completed 100 steps without OOMs or allocator retries in each run. Both fused trials calibrated all ranks. Every first-stage rank recorded 57,599 forward and 54,400 backward reductions, and every second-stage rank recorded 99,199 in each direction. All reported losses and gradient norms were finite. The two fused runs began at loss 0.43850154 and gradient norms 6.086125 and 6.086052. At step 7 their losses were 0.01679430 and 0.01569857 with gradient norms 0.583304 and 1.272587. Final losses were 0.00013268 and 0.00040361 with gradient norms 0.005546 and 0.019725. See the [control trajectories](ep-fanout.md). These full-run trajectories differ despite exact isolated layer replay. Convergence on other inputs remains untested.

## 中文摘要

把反置换的结果直接写到当前卡、目的卡或另一组的独立中转区域，减少整块物化和通信开销。组内先按专家顺序做 FP32 本地求和，再复现原生 BF16 跨卡相加顺序。每一行都要通过启动校准，否则整组继续用原生规约。

两轮百步分别为 33.089% 和 32.630% MFU。相对两轮对照中更快的一轮，较慢的候选仍提高吞吐 2.04%。最小采样显存余量为 1,883 MiB，换用其他输入须重新检查显存。两轮均未达到 35%。
