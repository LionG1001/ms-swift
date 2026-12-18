# Share input reads in 2048-wide RMSNorm backward

在 2048 列 RMSNorm 反向中共用输入读取，前向保留 TE。默认关闭，通过 `QWEN_WIDE_NORM=1` 启用。下表为同一组双机上的单项增量对照，百步验收另行记录。

## Mechanism and limits

Reuse TE's saved inverse RMS. With normalized row z, upstream d and scale w, compute g = d * w and dx = inv * (g - z * mean(g * z)). Accumulate d * z in FP32 over 64 rows per program, then reduce the partial weight gradients in a second kernel. The 256 by 2048 FP32 workspace occupies 2 MiB per call. Both standalone RMSNorm and the normalization in LayerNormLinear use this implementation. Other extension calls retain the original implementation.

The specialization requires 16,384 contiguous rows, BF16 inputs and scale, FP32 inverse RMS, ordinary gamma and zero SM margin. Other calls use TE. The order of FP32 reductions can change rounded gradients. Each entry compares the first eligible call against TE on every rank and rejects relative L2 errors above 0.001 for dx or 0.005 for dw. In 32 first-call checks the maxima were 2.11e-6 and 1.05e-5. These checks sample two calls per rank. They do not guarantee bitwise equality or convergence.

## Screening evidence

The control and candidate used the same two hosts and 16 devices, BF16, TP1, EP4, PP2 with 17 and 31 layers, sequence length 8192, microbatch 2 and global batch 512. Both used TE expert forward, with profiling disabled. These are incremental measurements in the integration of #5, #6, #7, #9, #10, #11, #12 and #14. Earlier optimizations in the sequence were held constant. Standalone speedups can differ.

| Run | Seconds per step | MFU | First loss | First gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Control | 46.41343 | 34.5607% | 0.43850154 | 6.086232 |
| Enabled | 46.13421 | 34.7699% | 0.43850154 | 6.085979 |

The mean over steps 6–20 improved by 0.27922 seconds. 15 of 15 paired steps were faster. First-step routing summaries matched. Sampled device peaks on the two hosts were 78520 and 79279 MiB. Every rank finished 20 steps with zero OOMs and allocator retries. The short screen used the first 20 steps of a 100-step cosine schedule. MFU uses 500 TFLOP/s per device. A repeated audio fixture cannot establish convergence.

## Reproduction and rollback

Run the local tests from the example directory with PyTorch and Triton installed. For a full run, follow the README host setup and use a separate work directory per trial. Repeat with the same environment and set the switch to zero for the control.

```bash
TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests
QWEN_WIDE_NORM=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```
