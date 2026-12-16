# EP4 row fanout on MUSA

## What changes

The AllGather dispatcher normally materializes four 64 MiB BF16 blocks per rank, then expands the rows for its local experts. The backward pass through the expert combine operation gathers the output gradient and applies the same row addressing. Both copies of a token have identical bits even when several experts on a card select it.

With `QWEN_EP_FANOUT=1`, the [dispatcher](../scripts/qwen_local_route_packets.py) publishes the local rows while the existing sparse routing path prepares its counts. Each consuming rank uses the [compact map](../scripts/qwen_compact_permutation.py) for the current microbatch to decide which rows to read. A block reads one selected token and writes it to every local destination. Rows with no local expert are skipped. Routing probabilities have separate destinations even when several experts share a hidden vector. The code uses neither sample IDs nor a cached routing distribution.

The [autograd functions](../scripts/qwen_ep_fanout.py) keep the forward map with its microbatch. The backward pass through combine uses it to distribute the incoming gradient. Both sums over ranks still use native BF16 ReduceScatter with the original shape. Local unpermutation and score gradients retain TE's mapping. An empty expert rank still participates in the exchange and both reductions.

## Where the rows live

Each of the eight devices allocates one 64 MiB MUSA IPC arena plus three 32-bit signal words outside the PyTorch allocator. Local ranks 0–3 and 4–7 form independent EP4 groups. Each source writes the first 8,192 rows on its own device. It splits the remaining rows into four stripes of 2,048 rows and stores them in the second halves of the other group's arenas. This uses more peer links during dispatch. The other group's kernels have no work to do on behalf of the sender.

For source lane `s` and stripe `j`, the relay lane is `(j - s) mod 4`. In that relay's second half the source owns slot `s`. The reader reconstructs the lane and offset from the source token number. The [kernel](../scripts/qwen_ep_fanout.mu) interleaves sixteen row bands in its launch order to spread requests across links. It never changes the row numbers consumed by the grouped GEMMs.

For each exchange, the producer waits for all four consumers of the previous generation before overwriting the buffer. It publishes a release signal after the copy. Readers wait for the four ready signals with system-scope acquire loads and signal completion after their stores. A stream change waits on the last consume event. A device poll timeout sets a sticky error checked at step end. Discard the run if that check fails. The local eight-rank Gloo group exchanges handles at startup and protects teardown. There is no eight-rank barrier in the exchange loop.

## Enable and check

Run from this example with fresh trial directories on two eight-device hosts with full local peer access, Gloo, and the MP31 MUSA compiler in the training image.

```bash
python -B -m unittest discover -s tests -v
export PROFILE=0 STEPS=100 MICRO_BATCH=2 GLOBAL_BATCH=512 DEVICE_TFLOPS=500
export QWEN_COMPACT_PERMUTATION=1 QWEN_LOCAL_ROUTE_PACKETS=1
QWEN_EP_FANOUT=0 bash launch_hosts.sh hostfile
QWEN_EP_FANOUT=1 bash launch_hosts.sh hostfile
```

The hostfile launcher selects peer exchange for the supported two-sample compact packet recipe. A standalone worker keeps the conservative default until the launcher supplies the recipe. Keep the example's TP1, EP4, PP2, top-8, 128 experts, 2,048 hidden dimensions, BF16 and fixed 16,384 tokens per source. The launcher checks the microbatch and dispatch prerequisites. The first dispatch runs natively to initialize TE. Each EP group then votes once on the row format, device and layout. A negative vote keeps the group on the native path. Unsupported topology, missing IPC access and changes to an active exchange layout fail the run.

Check each rank for `QWEN_EP_FANOUT rank=… active=True` and the final forward and backward counts. Check physical memory with the device monitor as the IPC allocation is external to PyTorch. Compare the step 6–100 mean and the last 20 steps separately. Report loss, gradient norm, retries and OOMs on the same schedule. Set the switch to zero on both nodes for rollback.

## How the path was tested

The CPU tests enumerate all eight-card publish and consume addresses and check the launch prerequisites. A separate one-host replay used both real EP4 groups with two independent random microbatches and two outstanding forwards. Only the outer 16-rank topology check and nonmember Gloo group were simulated. It compared the four router results, two outputs, two input gradients, the router gradient and 64 expert gradients against the native path. A separate FP32 AdamW update used each set of 65 gradients and cloned weights. Every checked tensor matched bitwise. This update check does not model optimizer sharding.

For the replay, A used native exchange and B enabled fanout. In BAABABBA order each visit used three warmups and twelve measured iterations. Taking the slowest of eight ranks for each iteration and then the median per visit gave 55.393–55.462 ms for A and 49.744–50.334 ms for B. The MUSA arena uses additional physical memory beyond the allocator counters.

The end-to-end timing uses the PR5 delivery base plus both independent optimizations in this fork's #6 and #7. Use the same split reuse and Q/K handling in both arms. This independent branch contributes only the fanout switch and the shared idle-device check. When integrating #6, keep its four-element packet including the splits and the fanout branch that follows the packet assignment.

```bash
export QWEN_MATE_REUSE_SPLITS=1 QWEN_FLAT_QK_BACKWARD=1
export PROFILE=0 STEPS=100 MICRO_BATCH=2 GLOBAL_BATCH=512 DEVICE_TFLOPS=500
export QWEN_FIRST_STAGE_LAYERS=17 QWEN_LAST_STAGE_LAYERS=31
export QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1
QWEN_EP_FANOUT=0 bash launch_hosts.sh hostfile
QWEN_EP_FANOUT=1 bash launch_hosts.sh hostfile
```

## Two-node results

All three jobs used 16 ranks, BF16 audio and text training, PP2 (17/31), EP4, sequence length 8,192, 100 steps and no profiler. The monitor identified the cards as X10000, 81,920 MiB each. The calculation uses 8,020,402,651,791,360 model FLOPs per rank per step divided by 500 TFLOP/s per card and the mean step time. The physical peaks are samples taken about every three seconds, including device allocations outside PyTorch.

| Run in order | Steps 6–100 s | MFU | Last 20 s | Last 20 MFU | Allocated / reserved peak GiB | Node peaks MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fanout | 50.165 | 31.976% | 50.284 | 31.901% | 70.130 / 70.775 | 78,190 / 79,231 |
| Off | 53.299 | 30.096% | 53.512 | 29.976% | 70.534 / 71.402 | 78,297 / 79,801 |
| Fanout repeat | 50.644 | 31.674% | 50.852 | 31.544% | 70.204 / 70.775 | 78,451 / 79,231 |

The first pair used identical runtime sources with just the fanout switch changed. The repeat used the formatted Python files, with the same kernels. Both enabled runs beat the control in all 19 corresponding five-step blocks. Throughput improved by 6.25% and 5.24%. The enabled means differed by 0.479 s, versus a gap of 2.655 s between the slower enabled run and control. The earlier #6 + #7 control averaged 54.052 s. A single machine pair and fixed input limit generalization.

Both launchers finished successfully for every run. Every rank completed 100 steps with no allocator retries or OOMs. In each enabled run each first-stage rank reported 57,599 forward exchanges including checkpoint replay and 54,400 backward exchanges. Each second-stage rank reported 99,199 in each direction.

| Run | Initial loss / grad norm | Step 7 loss / grad norm | Final loss / grad norm |
| --- | --- | --- | --- |
| Fanout | 0.43850154 / 6.086112 | 0.05797049 / 10.272328 | 0.00001836 / 0.001480 |
| Off | 0.43850154 / 6.086229 | 0.05832644 / 10.176541 | 0.00003496 / 0.002352 |
| Fanout repeat | 0.43850154 / 6.085872 | 0.03675857 / 8.712985 | 0.00039233 / 0.013461 |

All logged losses and gradient norms were finite. The trajectories differ across jobs, including between the two fanout runs. The fixed-input layer checks isolate exchange correctness. Full training here establishes throughput and short-run stability only. Reaching 35% would require a mean of 45.831 seconds or less.

## 中文摘要

每卡把本地 BF16 行分成两半，一半留在本卡，一半按条带写入另一组四卡的独立显存区域。每个消费卡按当前微批的实际路由读取所需行，同一个 token 在该卡命中多个专家时只需读一次。反向复用同一行号分发梯度。专家结果和输入梯度仍用原生 BF16 规约。标准双机配方自动启用，要求固定形状和机内八卡互访。

两次独立百步实验的稳态 MFU 分别为 31.976% 和 31.674%，同包关闭开关后为 30.096%。逐层随机输入回放通过逐位校验，整网训练轨迹存在差异。表中三轮 16 卡均无 OOM 或分配重试。
