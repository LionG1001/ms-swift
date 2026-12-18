# Split packed QKV in one pass for BHSD attention

Read the 5120-column projection once and emit Q, K and the BHSD V buffer. Keep native TE normalization and check output values, shapes and strides for the first four calls per rank.

## Integration

Requires PRs #7 and #25 with batch-major rotation. The delivery configuration sets `QWEN_PREPACK=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_PREPACK=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.284285 to 40.191178 s/step. The candidate was faster on 12/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
