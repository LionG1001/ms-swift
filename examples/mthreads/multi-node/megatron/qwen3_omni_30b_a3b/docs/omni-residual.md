# Accumulate the residual gradient in wide RMSNorm

Attach a single-use ticket to each retained input. Preserve BF16 rounding before adding the identity gradient. Compare dx and dgamma with the separate path on sampled calls. The gain was sensitive to the machine pair.

## Integration

Requires PR #19, 2048-wide hidden states, no dropout. The delivery configuration sets `QWEN_RESIDUAL=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_RESIDUAL=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.958969 to 40.878455 s/step. The candidate was faster on 11/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
