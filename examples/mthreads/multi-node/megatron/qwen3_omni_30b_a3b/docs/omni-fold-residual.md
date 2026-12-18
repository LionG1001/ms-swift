# Add the forward residual in the final EP4 store

Pair each ordinary MoE output with its own residual using a context variable. Validate storage identity and the tensor version before consuming the result. The measured difference was small and needs independent replication.

## Integration

Requires Residual gradient tickets and the split EP4 fold. The delivery configuration sets `QWEN_FOLD_RESIDUAL=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_FOLD_RESIDUAL=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.299786 to 40.284285 s/step. The candidate was faster on 9/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
