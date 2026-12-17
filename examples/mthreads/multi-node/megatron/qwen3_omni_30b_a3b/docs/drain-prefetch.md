# Overlap Adam state restore with pipeline drain

The first stage of the non-interleaved PP2 schedule finishes backward later than the second stage. The optimizer needs the paged BF16 moments and INT16 master remainders only when it updates the weights. The last backward pass provides a window for restoring these buffers on the first stage. This experiment leaves the second stage and the eviction path unchanged.

Enable `QWEN_DRAIN_PREFETCH=1` with `QWEN_OPTIMIZER_STATE_PAGING=1` in this example. Keep a fresh WORK directory for each run. Set the switch to 0 to go back to synchronous restoration. The example assumes one Swift trainer per process. The schedule wrapper counts backward calls using the current Swift microbatch count. Interleaved and other pipeline sizes are rejected. No change to the global Megatron microbatch calculator is needed.

* Allocate destinations on the training stream. Fall back to the synchronous path if the current allocation plus the state exceeds 60 GiB. The guard is for this 80 GiB class setup and cannot guarantee the absence of fragmentation or retries.
* Order the transfer stream after allocation, record the destination lifetime on that stream and retain the pinned source buffers. Record an event after all copies. At the optimizer boundary, wait on that event before making the full group of device buffers visible to Adam. The training exception path also attempts restoration.
* Compare every 16-bit word on the first prefetched update before publishing. Integer comparison preserves signed zeros and NaN payloads. A mismatch aborts the update. On the first successful prefetch, the training stream independently uploads one reference tensor at a time using the original restore operation and compares all elements on the device. This detects incorrect prefetches relative to normal restoration. Both read the same host buffers, so corruption before either upload is outside its scope. Timings include this check in step 2 when step 1 creates the optimizer state.
* Inspect QWEN_DRAIN per rank. For the 20-step integration candidate expect 19 launches and joins on stage 0, zero on stage 1, no skipped or pending transfers, and nonzero verified bytes on stage 0. The ready counter samples the event from the CPU. It does not measure device overlap. Verify full-run allocator and loss logs separately.

## 首段预取与回退

仅在本示例非交错 PP2 调度的首段、最后一次反向前，在辅助流发起 Adam 状态上传。原 CPU 换出路径与末段保持不变。按 Swift 的微批数倒计时，到更新入口先等待完成事件，首次逐位核对通过后才发布设备状态。超过 60 GiB 预算时沿用同步恢复。检查每卡启动、回收、跳过和未完成计数，单独检查显存、重试和数值。关闭 QWEN_DRAIN_PREFETCH 并用新 WORK 即可回退。

## Repeated 20-step screening

In the combined BF16 EP4 configuration through the local input and empty-payload changes, each 16-device pair ran 20 steps enabled and then 20 disabled, with identical source and a 100-step LR schedule. Both runs on each pair had the same first loss and routing load summary. There were 152 successful prefetches on each enabled run. No allocation retries or OOMs occurred.

| Pair | Off → on average, steps 6–20 | Faster steps | Saved in final five, per step | Saved across all 20 |
|---|---:|---:|---:|---:|
| A | 42.269819 → 42.256724 s | 10/15 | −36 ms | −0.748 s |
| B | 42.779889 → 42.695615 s | 12/15 | −32 ms | +2.459 s |

The same enabled runs were 27.8 ms slower and 41.2 ms faster per step than the earlier controls. There is insufficient evidence to enable prefetch by default. The microbatch count, full-state check and optional prefetch are independent of expert routing changes.

两组同代码开关对照在稳态分别只快 13.1 和 84.3 毫秒，最后五步两边都变慢。两组首步梯度范数相差约 0.0002，训练短测无法证明收敛。预取保持默认关闭，未纳入百步验收。
