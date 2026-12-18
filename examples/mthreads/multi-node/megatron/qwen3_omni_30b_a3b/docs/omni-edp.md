# Relay two-way expert data parallel buckets over eight local GPUs

Restrict IPC to matching expert buckets and local process groups. Synchronize stream phases and check the first all-gather and reduce-scatter against MCCL. An earlier trial had one allocation retry. The figures below use the clean repeat.

## Integration

Requires PR #20, TP1, PP2, EP4 and eight local GPUs. The delivery configuration sets `QWEN_EDP2_RELAY=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_EDP2_RELAY=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.681224 to 40.539946 s/step. The candidate was faster on 15/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
