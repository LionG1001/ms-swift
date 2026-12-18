# Prefetch peer validity and tune the ordered EP4 final sum

Read the four peer validity bits before the ordered loads. Keep the three rounded BF16 additions and one final residual or router addition. Limit block tuning to the regular joined sum. The original 480-block path remains available.

## Integration

Requires Route join and forward residual fusion. The delivery configuration sets `QWEN_EP_SUM_BLOCKS=192`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_EP_SUM_BLOCKS=480` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.191178 to 40.051566 s/step. The candidate was faster on 13/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
