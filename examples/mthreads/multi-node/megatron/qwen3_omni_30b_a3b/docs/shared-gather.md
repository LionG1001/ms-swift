# Gather shared parameter buckets once per update

在两次优化器更新都完成后，按桶收集一次参数。默认关闭，通过 `QWEN_ONE_GATHER=1` 启用。下表为同一组双机上的单项增量对照，百步验收另行记录。

## Mechanism and limits

The two Megatron distributed optimizers share one model chunk. On this revision each optimizer walks both the dense and expert bucket groups. Deferring parameter synchronization until both shards have been updated removes a redundant pass. Use the pinned ChainedOptimizer deferred-sync helper. Its name mentions MXFP8 because that is its original use case. The helper only changes synchronization timing and deduplicates bucket identities. The recipe keeps BF16 tensors and disables MXFP8 buffer reuse.

This opt-in adapter requires two synchronous distributed optimizers on one chunk, ordinary DDP buckets, state paging and no parameter gather overlap. A changed group identity, duplicate gather or missing gather raises an error. The native helper restores deferral flags in a finally block. Check two groups per successful update on each rank.

For a diagnostic run, also set QWEN_VERIFY_GATHER=1. The first update compares SHA-256 digests of every byte of every parameter buffer before and after a second gather. The test covered 7,703,326,208 bytes per first-stage rank and 11,171,278,336 bytes per last-stage rank. All 16 ranks matched. This tests idempotence. The control run separately checks training behavior. Keep this expensive diagnostic off for timing.

## Screening evidence

The control and candidate used the same two hosts and 16 devices, BF16, TP1, EP4, PP2 with 17 and 31 layers, sequence length 8192, microbatch 2 and global batch 512. Both used TE expert forward, with profiling disabled. These are incremental measurements in the integration of #5, #6, #7, #9, #10, #11, #12 and #14. Earlier optimizations in the sequence were held constant. Standalone speedups can differ.

| Run | Seconds per step | MFU | First loss | First gradient norm |
| --- | ---: | ---: | ---: | ---: |
| Control | 46.13421 | 34.7699% | 0.43850154 | 6.085979 |
| Enabled | 45.99391 | 34.8759% | 0.43850154 | 6.086198 |

The mean over steps 6–20 improved by 0.14029 seconds. 14 of 15 paired steps were faster. First-step routing summaries matched. Sampled device peaks on the two hosts were 78498 and 79271 MiB. Every rank finished 20 steps with zero OOMs and allocator retries. The short screen used the first 20 steps of a 100-step cosine schedule. MFU uses 500 TFLOP/s per device. A repeated audio fixture cannot establish convergence.

## Reproduction and rollback

Run the local tests from the example directory with PyTorch and Triton installed. For a full run, follow the README host setup and use a separate work directory per trial. Repeat with the same environment and set the switch to zero for the control.

```bash
TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests
QWEN_ONE_GATHER=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```
