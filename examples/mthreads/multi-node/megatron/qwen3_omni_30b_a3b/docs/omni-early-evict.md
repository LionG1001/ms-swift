# Overlap PP0 Adam state eviction with the first microbatch

Copy BF16 moments and INT16 remainders on a separate stream, retain source allocations through the event, verify the first payload and publish before reuse. Preserve the synchronous path on PP1.

## Integration

Requires Non-interleaved PP2, optimizer state paging and #20 for the combined run. The delivery configuration sets `QWEN_EARLY_EVICT=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_EARLY_EVICT=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 41.043485 to 40.958969 s/step. The candidate was faster on 11/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
