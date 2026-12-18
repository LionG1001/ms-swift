# Balance local expert slots across MATE tiles

Use five capacity-constrained bins and a reversible permutation inside each rank. Remap the mask prefix and device splits together and restore before global expert migration. Keep logical counts for traffic statistics.

## Integration

Requires PRs #11, #12 and #24 with cached splits. The delivery configuration sets `QWEN_SLOT_BALANCE=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_SLOT_BALANCE=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 41.497376 to 41.299767 s/step. The candidate was faster on 14/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
