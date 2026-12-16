# Write Q/K normalization gradients directly to the grouped projection

## Where the time goes

One decoder attention projection produces a BF16 matrix with 16,384 rows and 5,120 columns. Each of four groups contains eight 128-wide query heads, one key and one value. The usual backward materializes separate Q/K gradients, then reconstructs the grouped projection gradient. Each additional full read or write of this projection moves 160 MiB per layer per microbatch. The last pipeline stage processes 31 layers and 32 microbatches per training step.

[The optional path](../scripts/qwen_flat_qk.py) keeps Megatron's linear projection. It requests the unsplit result and checks the returned layout. It calls Transformer Engine's native RMSNorm forward on flat query and key rows and saves the input rows and reciprocal RMS. The value tensor receives its own contiguous 16 MiB of storage. A narrow view could otherwise keep all 160 MiB alive alongside the flat inputs.

## Backward and precision

For a head of width 128, let `r = rsqrt(mean(x²) + eps)`, `z = x r` and `u = dy γ`. The input gradient is `r (u − z mean(z u))`. The scale gradient is the sum of `dy z` over rows.

Two Triton launches process Q and K respectively. They read the actual strides of each upstream gradient, reduce in FP32 and store BF16 input gradients at disjoint offsets in a single output. A query head h starts at `1280 * (h // 8) + 128 * (h % 8)` within its token. A key head h starts at `1280 * h + 1024`. The value gradient is copied into the final 128 columns of each group. The scale gradient uses FP32 block sums followed by a reduction across blocks and a cast to the parameter dtype.

The reduction tree differs from the native backward. Small differences after BF16 rounding can affect later top-8 routing decisions. Compare the same inputs and upstream gradients before interpreting differences between independent training runs.

## Scope and reproduction

The switch defaults to zero. It targets training with MUSA BF16, TP1, 8,192 tokens per sequence, two sequences per microbatch, 32 query heads, four KV groups and 128-wide heads. It requires the unmodified Transformer Engine RMSNorm modules with epsilon `1e-6`, no zero-centered scale and no module hooks. Incompatible modes and shapes use the original method. An unexpected packed layout after projection raises an error.

Run from the example directory with the same hostfile and fixtures. The interpreter test uses a CPU normalization reference and exercises the actual Triton backward, including strided upstream gradients and partial blocks.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests -v
PROFILE=0 STEPS=100 QWEN_FLAT_QK_BACKWARD=0 bash launch_hosts.sh hostfile
PROFILE=0 STEPS=100 QWEN_FLAT_QK_BACKWARD=1 bash launch_hosts.sh hostfile
```

Inspect `QWEN_FLAT_QK_BACKWARD` on every rank at exit. Check the hit and fallback counts, the loss and gradient norm series, peak memory and allocator retries. Compare steps 6–100 and 81–100 with identical data and learning-rate schedules.

## 中文原理

QKV 投影每个 token 有 4 组，每组依次放 8 个 Q 头、1 个 K 头和 1 个 V 头。保留原生投影和 Transformer Engine 的 RMSNorm 前向。反向按上游梯度的实际步长读取，以 FP32 计算归一化梯度，直接写到对应的 Q 和 K 槽位，V 梯度原样复制。这样省去单独生成两份梯度后再拼接的读写。

反向只保留前向归一化需要的平坦 Q 和 K 输入、权重及逆均方根，另为 V 分配 16 MiB。这样可防止一小段 V 视图把整块 160 MiB 的投影保留到反向。反向规约顺序有变化，舍入差异可能影响后续专家路由。先用相同输入和上游梯度比较算子误差，再看百步训练的稳定性和速度。默认关闭，可按上面的命令单独启用。

## Measurements

The control used PR5 at `2ff86428`. All trials used the same prepared two-node environment and the same idle-column parser. Each ran 100 steps on 16 X10000 devices with BF16 audio and text training, 8,192 tokens, GBS 512, microbatch 2, EP4, PP2 (17/31), WORLD pipeline communication and profiling disabled. The model and fixture hashes matched. The effective training settings differed only by `QWEN_FLAT_QK_BACKWARD=1`. MFU uses total model FLOPs divided by total elapsed step time and 500 TFLOP/s per device.

| Trial | Steps 6–100 s/step | MFU | Steps 81–100 s/step | MFU | Peak sampled MiB by node |
| --- | ---: | ---: | ---: | ---: | ---: |
| PR5 | 54.906 | 29.215% | 55.218 | 29.050% | 78,297 / 79,358 |
| Flat Q/K backward | 54.188 | 29.602% | 54.695 | 29.328% | 78,417 / 80,242 |
| PR5 repeat | 54.455 | 29.457% | 54.663 | 29.345% | 78,638 / 79,218 |

Throughput changed by **+1.32%** versus the first control and **+0.49%** versus its repeat. These are separate runs on the same machines. The difference between controls gives context for run-to-run variation. Both nodes finished each run, MPI returned zero and all 16 ranks recorded every step with zero allocator retries and zero OOMs. The enabled run peaked at 71.33 GiB allocated and 71.83 GiB reserved. All 1,228,800 attention calls used the flat Q/K path. No fallback was recorded.

The throughput gain narrowed near the end. Steps 81–100 took 0.032 s/step longer than the faster control. The maximum sampled memory use left 1,678 MiB free on an 81,920 MiB device. Keep the switch opt-in and recheck memory when changing the fixture or layer split.

A separate replay exercised two in-flight attention microbatches on each of eight devices with fixed BF16 inputs. It included the projections, Q/K normalization, rotary embedding and attention. Each device contributed 48 samples per mode over four visits. The median of the per-device median forward-plus-backward times dropped from 40.252 to 38.674 ms. All eight devices improved. Both modes retained 1000.5 MiB after the forwards and reached 2330.5 MiB of incremental peak allocation.

With identical strided upstream gradients the Q, K, V outputs and V gradient matched bit for bit. At most 1,194 of 83,886,080 dQKV elements per device differed. The maximum relative L2 error was 6.09e-06 for dQKV, 6.03e-05 for the Q scale gradient and 0 for the K scale gradient. A single isolated FP32 AdamW update of both scale vectors matched on all eight devices. Across the complete attention block the outputs matched exactly. The maximum relative L2 difference across the measured gradients was 0.000559, compared with 0.000632 for a repeat of native attention.

| Trial | Loss at 1 | Grad norm at 1 | Loss at 7 | Grad norm at 7 | Loss at 100 | Grad norm at 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PR5 | 0.43850154 | 6.086231 | 0.03752339 | 7.701734 | 0.00056499 | 0.020099 |
| Flat Q/K backward | 0.43850154 | 6.086225 | 0.03019492 | 4.635105 | 0.00036196 | 0.019045 |
| PR5 repeat | 0.43850154 | 6.086021 | 0.06310980 | 12.203208 | 0.00046389 | 0.013163 |

All 100 logged losses and gradient norms were finite. Full training trajectories differed. Against the first control, the largest absolute gradient norm difference was 4.777809 at step 26. The control repeat differed by up to 6.134817. These short fixed-fixture runs test stability and throughput. They do not establish equal convergence on other data.

## 百步结果

固定音频和文本输入、训练日程及 MFU 核算口径，开关打开后，第 6–100 步平均每步 54.188 秒，MFU 为 29.602%。相对两次原版对照，吞吐分别变化 +1.32% 和 +0.49%。每个 rank 都跑满 100 步，没有显存分配重试或 OOM。八卡回放的前向逐位一致。反向有 BF16 舍入差异，固定上游梯度时 dQKV 的最大相对 L2 误差为 6.09e-06。完整训练的 loss 和梯度范数全程有限，但轨迹存在差异，具体数值见上表。默认保持关闭。

末 20 步相对较快对照每步慢 0.032 秒。物理显存采样的最小余量为 1,678 MiB。更换数据或重新划分流水层数时需要重新验证显存。
