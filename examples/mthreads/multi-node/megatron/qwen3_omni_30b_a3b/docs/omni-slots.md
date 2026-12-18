# Balance local expert slots across MATE tiles

For 60 MPs the 48 FC1 and 24 FC2 tiles per expert each repeat every five experts. The five bins have capacities 7, 7, 6, 6, 6. For 56 MPs both periods become seven, with capacities 5, 5, 5, 5, 4, 4, 4. The period is the MP count divided by its greatest common divisor with the tile count.

In either case FC1 omits one bin per MP. FC2 covers two bins on 60 MPs and three on 56 MPs. Relabel equal-capacity bins to minimize the largest FC2 load while keeping FC1's worst load unchanged. Cache the candidate permutations and use the same tie order as the original 60 MP plan. Keep the permutation local to each rank. Remap the mask prefix and device splits together and restore before global expert migration. Keep logical counts for traffic statistics.

## Integration

Requires PRs #11, #12 and #24 with cached splits. The delivery configuration sets `QWEN_SLOT_BALANCE=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_SLOT_BALANCE=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 41.497376 to 41.299767 s/step. The candidate was faster on 14/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
