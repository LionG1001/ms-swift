# Pack single-channel audio planes before the first convolution

Pack transposed planes and set the singleton channel stride explicitly. Check input and output bits on each new chunk size. Reserve and release 2 GiB on PP0 before the first receive. Unrecognized strides use the native convolution.

## Integration

Requires Audio checkpointing, PP0 only. The delivery configuration sets `QWEN_FIRST_CONV_NHWC=1`. The host launcher, cross-module calls and shared feature checks are reviewed in the final integration change. This component does not switch on the full recipe by itself. To roll back, disable dependent consumers first and set `QWEN_FIRST_CONV_NHWC=0` on both hosts before a fresh launch.

## Evidence

Integrated BF16 screening, 16 GPUs, profiler off, steps 6–20 of 20. Mean time went from 44.682936 to 44.596275 s/step. The candidate was faster on 12/15 paired steps. These are source experiment results. The isolated review branch has no standalone GPU performance claim.
