# Pack attention output gradients while computing delta

Write dO in BHSD storage while computing the per-row dot product. Keep accumulation order within the 16-lane group. Check both the gradient copy and the FP32 delta against the unpacked path.

## Integration

Requires Joint attention backward and the checked MATE layout. The delivery configuration sets `QWEN_DOT_PACK=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_DOT_PACK=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.767143 to 40.681224 s/step. The candidate was faster on 15/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
