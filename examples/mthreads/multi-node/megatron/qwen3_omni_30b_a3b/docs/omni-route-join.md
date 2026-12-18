# Overlap EP4 gradient folding with router backward

Keep a separate IPC arena for reverse route traffic. Submit row collection on an auxiliary stream and join on the corresponding autograd edge. Require matching packet generation and input ownership. This overlaps router work, not expert GEMMs.

## Integration

Requires PRs #21, #27 and #30, sparse fold and ordered BF16 sums. The delivery configuration sets `QWEN_ROUTE_JOIN=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_ROUTE_JOIN=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 40.402258 to 40.299786 s/step. The candidate was faster on 13/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
