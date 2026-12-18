# Join causal attention backward with QK rotation and normalization

Keep the native forward. Restrict backward to the checked BHSD layout, 56 or 60 physical MPs and a pinned MUBIN digest. Share state for GQA reduction, inverse rotation and QK gradients. The optional dO path requires the separate packing header.

## Integration

Requires PRs #25 and #26 with packed rotation and a single QKV consumer. The delivery configuration sets `QWEN_JOINT_FA=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_JOINT_FA=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 41.299767 to 41.043485 s/step. The candidate was faster on 15/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
