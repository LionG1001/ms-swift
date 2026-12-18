# Reuse physical MATE expert row counts in forward

Use the dispatch cache in both forward projections. Check the first 16 lookups against freshly materialized INT32 counts. Preserve the original allocation path when the cache is absent.

## Integration

Requires PRs #6, #12, #14 and #24. Keep device counts in weight order. The delivery configuration sets `QWEN_FORWARD_SPLITS=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_FORWARD_SPLITS=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 44.218404 to 44.137846 s/step. The candidate was faster on 12/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
