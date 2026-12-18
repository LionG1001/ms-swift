# Restore Adam state in slices during the last PP0 backward

Schedule twelve bounded copies in the last backward. Hold pinned storage until the completion event. Reject corrupted payloads and fall back when the budget is insufficient. Do not stack whole-state prefetch from #31.

## Integration

Requires Early eviction and joint attention backward. The delivery configuration sets `QWEN_STAGED_RETURN=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_STAGED_RETURN=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.539946 to 40.402258 s/step. The candidate was faster on 13/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
