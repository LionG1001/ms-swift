# Skip empty expert contributions in EP4

The final sum needs exactly one BF16 contribution from each of four sources, including a positive zero when the source has no local expert for that token. Previously every source wrote a full 4 KiB row even for this case. This path sends a presence byte for every source and row. A missing contribution uses a register filled with zeros. The calibrated order and all three rounded BF16 additions stay unchanged. Expert accumulation still uses FP32 in expert order.

## Buffer lifetime and routing

A fold starts after the preceding epoch has been consumed. Each source writes 16,384 bytes per destination into the first 64 KiB of its EP group's direct publication space. No other group uses this region. Every slot is overwritten on every call. Other sources write disjoint intervals. Fold payloads still start after the 64 MiB publication area. The ready signal follows both the flags and the data. The next operation waits for all consumers before overwriting either region.

The compact index has eight consecutive slots per token, with negative values after the last valid index. A negative first slot means zero matches. In backward, all eight probability gradients for such a token are explicitly set to zero. Nonempty tokens follow the original index order. The optimized transport also changes the 16 row bands from 6 push, 6 relay and 4 pull to 5 push, 6 relay and 5 pull. Diagonal writes remain local. Relay storage size stays unchanged.

## Enable and check

Use the pinned BF16 16-device example with two contiguous EP4 groups on each host. Deploy the same Python and MUSA sources to all ranks. Start a fresh WORK.

```bash
export QWEN_EP_FANOUT=1 QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1
export QWEN_SKIP_EMPTY_FOLD=1
bash launch_hosts.sh hostfile
```

All eight devices must opt in and complete fold calibration before using the new transport. The local input read switch is independent. Check for QWEN_SKIP_EMPTY_FOLD active=True on all ranks. In the first four calls per direction, the reference path executes a second complete fold epoch on the same input. Both the reduced output and any packed probability gradient must be bitwise identical. Verify checks=[4, 4] and matching forward and backward counts with QWEN_EP_FOLD. Reject runs with timeout markers, allocator retries or missing ranks.

Set QWEN_SKIP_EMPTY_FOLD=0 (default) on all workers and restart to restore both explicit zero writes and the original band split. CPU tests exercise dispatch, empty tensors and signed-zero mismatch detection. Actual IPC, calibration and numerical stability require multi-device validation.
