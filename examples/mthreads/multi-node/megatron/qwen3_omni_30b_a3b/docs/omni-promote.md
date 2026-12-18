# Promote calibrated EP4 layers after the first step

Install a promotion callable after EP4 calibration. Change ownership only between complete steps, exclude active slot mappings and require four extra TE checks per projection.

## Integration

Requires Physical layout, cached splits, #24 and local slot balancing. The delivery configuration sets `QWEN_PROMOTE_WARMUP=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_PROMOTE_WARMUP=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.878455 to 40.767143 s/step. The candidate was faster on 13/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
