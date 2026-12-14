# Reuse the expert row counts in MATE backward

## Why this can help

An EP4 rank owns 32 of the 128 experts. Its dispatch mask has one column per local expert, in logical expert order. The column sums determine the boundaries for every grouped multiplication in the same MoE layer. The two projections have different widths, yet neither changes the number of tokens assigned to each expert.

In the 31-layer pipeline stage, 32 microbatches per step × 31 layers × 2 projections × 2 gradients give **3,968 potential uploads per rank per step**. Each upload is only 128 bytes. Creating a device tensor from a Python list also entails host staging, submission and synchronization on the backward path. This change targets those operations. The MATE GEMM kernels, expert ordering and BF16 accumulation stay the same.

## Data flow and lifetime

1. In [the sparse dispatcher](../scripts/qwen_local_route_packets.py), the auxiliary stream computes the original INT64 column sums and schedules the existing pinned host copy. It also casts the sums to INT32 before recording the completion event. At the supported maximum of 65,536 tokens per source and four sources, a single column fits comfortably in INT32.
2. [Permutation](../scripts/qwen_permute_reuse.py) already waits for that event to read the host counts. It publishes the completed tensor to a process-local [cache](../scripts/qwen_mate_splits.py) only after that wait. The CPU list is still available to Transformer Engine.
3. [MATE](../scripts/qwen_mate_wgrad.py) looks up the device and the full ordered tuple of 32 row counts. Two in-flight microbatches can have the same total and different expert boundaries. An exact tuple match makes the tensor interchangeable across layers and microbatches, even with empty experts or checkpoint replay.
4. A lock protects publication and lookup across the autograd worker and the training thread. Entries are read-only. A hit records the consuming MUSA stream so the allocator cannot recycle storage during queued work. A miss builds the original tensor. Evicting the oldest publication beyond 128 entries bounds the live payload to 16 KiB per process, excluding allocator overhead and in-flight storage.

## Run and verify

From the example directory, prepare the same two-node hostfile and inputs for both runs. Use a fresh trial for each command.

```bash
python -B -m unittest discover -s tests -v
PROFILE=0 STEPS=100 QWEN_MATE_REUSE_SPLITS=0 bash launch_hosts.sh hostfile
PROFILE=0 STEPS=100 QWEN_MATE_REUSE_SPLITS=1 bash launch_hosts.sh hostfile
```

The switch defaults to zero. It requires local route packets and at least one MATE gradient path. The hostfile launcher enables both by default. Look for `QWEN_MATE_REUSE_SPLITS` at process exit. Compare hits plus misses with the sum of the four MATE projection counters. Evictions count old publications and do not imply misses. Inspect loss, gradient norms and memory on all ranks before comparing steps 6–100 and 81–100.

## 中文原理

稀疏分发已在设备上算出本地 32 个专家分别接收多少行。FC1 和 FC2 改变特征宽度，行边界保持一致，因此两层的输入梯度和权重梯度都能复用这组计数。末段每卡每步最多省去 3,968 次小张量上传。收益来自减少反向路径上的主机提交和等待，GEMM 算法和 BF16 累加顺序保持原样。

辅助流保留原有的 INT64 主机副本，并在同一完成事件之前生成 INT32 设备副本。主线程等到原有事件完成后才发布。查找时同时匹配设备、32 个专家的行数和顺序，允许多个微批交错反传。缓存按发布顺序保留最近 128 个键。命中时登记反向消费流，防止提前回收。未命中时按原路径上传。按上面的命令分别跑开关两组，在每个 rank 的退出日志中核对命中次数、回退次数及四种梯度投影的总数。

## Measurements

The control used PR5 at `2ff86428`. All trials used the same prepared two-node environment and the same idle-column parser. Each ran 100 steps on 16 X10000 devices with BF16 audio and text training, 8,192 tokens, GBS 512, microbatch 2, EP4, PP2 (17/31), WORLD pipeline communication and profiling disabled. The model and fixture hashes matched. The effective training settings differed only by `QWEN_MATE_REUSE_SPLITS=1`. MFU uses total model FLOPs divided by total elapsed step time and 500 TFLOP/s per device.

| Trial | Steps 6–100 s/step | MFU | Steps 81–100 s/step | MFU | Peak sampled MiB by node |
| --- | ---: | ---: | ---: | ---: | ---: |
| PR5 | 54.906 | 29.215% | 55.218 | 29.050% | 78,297 / 79,358 |
| Device splits | 54.403 | 29.485% | 54.592 | 29.383% | 79,519 / 79,480 |
| PR5 repeat | 54.455 | 29.457% | 54.663 | 29.345% | 78,638 / 79,218 |

Throughput changed by **+0.92%** versus the first control and **+0.09%** versus its repeat. These are separate runs on the same machines. The difference between controls gives context for run-to-run variation. Both nodes finished each run, MPI returned zero and all 16 ranks recorded every step with zero allocator retries and zero OOMs. The enabled run peaked at 70.30 GiB allocated and 71.25 GiB reserved. All 4,915,200 MATE gradient lookups hit. The 16 ranks published 1,254,400 vectors. No fallback uploads were required.

A separate eight-device replay used two EP4 groups and two in-flight microbatches with fixed synthetic BF16 inputs. Each mode contributed 48 timed samples over four alternating visits. Taking the median of each sample's slowest rank, forward plus backward changed from 56.300 to 55.533 ms. Each rank matched both routing maps and probabilities, all 69 output and gradient tensors bit for bit, and one isolated FP32 AdamW update of 65 parameters. This update check excludes distributed optimizer sharding.

A separate seven-step diagnostic used the first seven learning rates of the 100-step schedule. All 344,064 device row vectors matched the live Transformer Engine counts across 16 ranks. On steps 1 and 7 we also replayed the first microbatch of both FC1 and FC2 input and weight gradients with freshly uploaded counts and identical accumulation inputs. All 3,072 projections (399,431,958,528 gradient elements) matched bit for bit. The extra synchronization and duplicate GEMMs make this diagnostic unsuitable for timing. Its step 7 gradient norm was 14.542907.

The throughput margin against the faster control was only 0.09%, smaller than the 0.83% spread between the two controls. Treat the end-to-end effect as a small observed gain with uncertain repeatability.

| Trial | Loss at 1 | Grad norm at 1 | Loss at 7 | Grad norm at 7 | Loss at 100 | Grad norm at 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PR5 | 0.43850154 | 6.086231 | 0.03752339 | 7.701734 | 0.00056499 | 0.020099 |
| Device splits | 0.43850154 | 6.085979 | 0.01838008 | 0.865785 | 0.00002880 | 0.003198 |
| PR5 repeat | 0.43850154 | 6.086021 | 0.06310980 | 12.203208 | 0.00046389 | 0.013163 |

All 100 logged losses and gradient norms were finite. Full training trajectories differed. Against the first control, the largest absolute gradient norm difference was 6.835949 at step 7. The control repeat differed by up to 6.134817. These short fixed-fixture runs test stability and throughput. They do not establish equal convergence on other data.

## 百步结果

固定音频和文本输入、训练日程及 MFU 核算口径，开关打开后，第 6–100 步平均每步 54.403 秒，MFU 为 29.485%。相对两次原版对照，吞吐分别变化 +0.92% 和 +0.09%。每个 rank 都跑满 100 步，没有显存分配重试或 OOM。八卡固定输入回放逐项一致。完整训练的 loss 和梯度范数全程有限，但轨迹存在差异，具体数值见上表。默认保持关闭。

真实训练额外核对了 344,064 组行数。第 1、7 步首个微批共 3,072 次专家梯度投影，使用原版上传方式重算的结果逐位相同。相对较快对照的吞吐提升只有 0.09%，小于两次对照之间的差异。
