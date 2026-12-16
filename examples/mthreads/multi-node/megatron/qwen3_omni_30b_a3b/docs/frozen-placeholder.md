# Reuse a frozen vision placeholder

仅复用冻结视觉塔的空白图像结果，保留真实视觉输入的原始路径。默认关闭，通过 `QWEN_FROZEN_VISION_PLACEHOLDER=1` 启用。下表为同一组双机上的单项增量对照，百步验收另行记录。

## Mechanism and limits

The pinned bridge creates the same blank image when a batch contains neither images nor videos. Run the actual tower on the first such batch. Reuse its detached pooler and DeepStack values for this unchanged tower. The bridge still creates the placeholder and combines the values with each new embedding.

A weak per-tower cache tracks tensor identity, versions, dtype, device, training and autocast state. Real images and videos always go through the original tower. Trainable parameters, active dropout, unsupported hooks and inference tensors bypass reuse. The supported bridge has a fixed placeholder and deterministic tower. Disable reuse if a custom bridge, mutable non-tensor configuration or out-of-band weight writes change these assumptions. Only the audio-only part of a workload benefits.

Check one fill and 639 hits per first-stage rank in a 20-step all-audio run. The test changes weights, supplies a real input and unfreezes the tower to check invalidation and gradients.

## Screening evidence

The control and candidate used the same two hosts and 16 devices, BF16, TP1, EP4, PP2 with 17 and 31 layers, sequence length 8192, microbatch 2 and global batch 512. Both used TE expert forward, with profiling disabled. These are incremental measurements in the integration of #5, #6, #7, #9, #10, #11, #12 and #14. Earlier optimizations in the sequence were held constant. Standalone speedups can differ.

| Run | Seconds per step | MFU | First loss | First gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Control | 46.64044 | 34.3925% | 0.43850154 | 6.086270 |
| Enabled | 46.41343 | 34.5607% | 0.43850154 | 6.086232 |

The mean over steps 6–20 improved by 0.22701 seconds. 15 of 15 paired steps were faster. First-step routing summaries matched. Sampled device peaks on the two hosts were 78651 and 79269 MiB. Every rank finished 20 steps with zero OOMs and allocator retries. The short screen used the first 20 steps of a 100-step cosine schedule. MFU uses 500 TFLOP/s per device. A repeated audio fixture cannot establish convergence.

## Reproduction and rollback

Run the local tests from the example directory with PyTorch and Triton installed. For a full run, follow the README host setup and use a separate work directory per trial. Repeat with the same environment and set the switch to zero for the control.

```bash
TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests
QWEN_FROZEN_VISION_PLACEHOLDER=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```
