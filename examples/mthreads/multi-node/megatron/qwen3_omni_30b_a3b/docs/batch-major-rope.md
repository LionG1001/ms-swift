# Store mRoPE outputs in batch-major order

按批次优先的存储顺序写入旋转结果，保持逻辑张量形状。默认关闭，通过 `QWEN_MROPE_BATCH_FIRST=1` 启用。下表为同一组双机上的单项增量对照，百步验收另行记录。

## Mechanism and limits

Keep the sequence-major shape passed to Megatron. In the grouped paired rotation kernel, permute the destination token index so that the batch-major view consumed by attention is contiguous. Copy V into the corresponding layout while splitting the packed projection. The inverse rotation still reads the incoming strides and writes the original sequence-major gradient.

This branch targets #7. The opt-in path expects the paired 2048-element tile and the flat Q/K backward. It keeps the two TE normalization calls, the BF16 rounding points and the original attention backend. Check the batch-first counter for two calls per layer and microbatch. The interpreter test exercises both head counts, a partial tile and strided gradients.

## Screening evidence

The control and candidate used the same two hosts and 16 devices, BF16, TP1, EP4, PP2 with 17 and 31 layers, sequence length 8192, microbatch 2 and global batch 512. Both used TE expert forward, with profiling disabled. These are incremental measurements in the integration of #5, #6, #7, #9, #10, #11, #12 and #14. Earlier optimizations in the sequence were held constant. Standalone speedups can differ.

| Run | Seconds per step | MFU | First loss | First gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Control | 46.87184 | 34.2227% | 0.43850154 | 6.086333 |
| Enabled | 46.64044 | 34.3925% | 0.43850154 | 6.086270 |

The mean over steps 6–20 improved by 0.23139 seconds. 15 of 15 paired steps were faster. First-step routing summaries matched. Sampled device peaks on the two hosts were 78470 and 79377 MiB. Every rank finished 20 steps with zero OOMs and allocator retries. The short screen used the first 20 steps of a 100-step cosine schedule. MFU uses 500 TFLOP/s per device. A repeated audio fixture cannot establish convergence.

## Reproduction and rollback

Run the local tests from the example directory with PyTorch and Triton installed. For a full run, follow the README host setup and use a separate work directory per trial. Repeat with the same environment and set the switch to zero for the control.

```bash
TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests
QWEN_MROPE_BATCH_FIRST=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```
