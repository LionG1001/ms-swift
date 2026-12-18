# Build the row map during EP4 publication

在 EP4 发布隐藏态时提前构建专家行映射。默认关闭，通过 `QWEN_EARLY_MAP=1` 启用。下表为同一组双机上的单项增量对照，百步验收另行记录。

## Mechanism and limits

Start publishing contiguous BF16 activations on the current stream. On the auxiliary stream, count mask entries in tiles and reuse those counts for both CPU expert sizes and the prefix sum. This removes a second scan of the routing mask. The CPU event still covers the pinned host copy. A separate device event protects the map and probability storage until the consumer takes ownership on its own stream.

The arena holds one pending map. A missing publication, a second outstanding map or a different pair of source pointers is an error. Unused slots retain their sentinel. The mask determines the local expert and token order, including zero-row experts.

This branch targets #9. Enable the existing EP4 fanout path with local packets and compact permutation. With #12, count tiles in physical order and reverse the totals for logical traffic accounting before publishing physical splits. The combination test also used the split cache from #6. Check that the early-map hit count equals the fanout forward count on each rank.

## Screening evidence

The control and candidate used the same two hosts and 16 devices, BF16, TP1, EP4, PP2 with 17 and 31 layers, sequence length 8192, microbatch 2 and global batch 512. Both used TE expert forward, with profiling disabled. These are incremental measurements in the integration of #5, #6, #7, #9, #10, #11, #12 and #14. Earlier optimizations in the sequence were held constant. Standalone speedups can differ.

| Run | Seconds per step | MFU | First loss | First gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Control | 47.14229 | 34.0264% | 0.43850154 | 6.086017 |
| Enabled | 46.92232 | 34.1859% | 0.43850154 | 6.086228 |

The mean over steps 6–20 improved by 0.21998 seconds. 15 of 15 paired steps were faster. First-step routing summaries matched. Sampled device peaks on the two hosts were 78494 and 79534 MiB. Every rank finished 20 steps with zero OOMs and allocator retries. The short screen used the first 20 steps of a 100-step cosine schedule. MFU uses 500 TFLOP/s per device. A repeated audio fixture cannot establish convergence.

## Reproduction and rollback

Run the local tests from the example directory with PyTorch and Triton installed. For a full run, follow the README host setup and use a separate work directory per trial. Repeat with the same environment and set the switch to zero for the control.

```bash
TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests
QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1 QWEN_EP_FANOUT=1 QWEN_EARLY_MAP=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```
