# Store BF16 attention inputs in head-major order

训练时保留序列优先的逻辑接口，把 Q、K、V 的物理存储改为每个头按序列连续。反向以视图传入输出和上游梯度。默认关闭。该方案单独基于 #17，参考 #13 的注意力布局，绕开其余实验改动。下面的整网计时来自组合筛选，尚未完成百步验收。

## Layout and bounds

Let S, B, H and D denote sequence length, batch size, head count and head width. This change keeps the public Megatron shape [S,B,H,D]. In paired mRoPE, a token t selects sequence index s = t // B and batch index b = t % B. Store an element at (((b H + h) S + s) D + d). Q and K go directly to the destination. The V slice is copied once into the same layout. The resulting [B,H,S,D] view is contiguous. The inverse rotation and normalization gradients use the input strides.

The TE FlashAttention wrapper ordinarily packs [B,S,H,D] after the transpose. For this specific layout we keep the transpose as a view. The native dense backward consumes Q, K and V in head-major order. It accepts strides for the upstream gradient and the saved output, eliminating two copies of 128 MiB each per layer and microbatch. The native kernel computes dQ, dK and dV as before. The returned gradient tensors keep their original logical shapes.

This adapter depends on the installed TE implementation. It checks the source before replacing the BF16 conversion in a separate callable. It leaves the original class method available for fallback. A changed source pattern raises at setup. The view path requires BF16 MUSA tensors, training with zero dropout, S=8192, B=2, Hq=32, Hkv=4, D=128 and the expected physical strides. The first matching output is checked against the original TE wrapper on every rank. The dense backward rejects a changed layout. It is specific to the existing direct-output path and native causal attention.

## Enable and revert

Use these settings with the existing BF16 recipe.

```bash
export QWEN_MROPE=1 QWEN_MROPE_PAIRED=1 QWEN_MROPE_PAIRED_BLOCK=2048
export QWEN_MROPE_BATCH_FIRST=1
export QWEN_FLASH_DIRECT_OUTPUT=1 QWEN_FLASH_DIRECT_BWD=1
export QWEN_ATTENTION_BHSD=1
```

Set `QWEN_ATTENTION_BHSD=0` before launching to revert. Verify the initial `QWEN_HEAD_VIEW` check, one direct backward per attention call, and one extra direct forward per rank. In the 17/31 split, 32 microbatches and 20 steps produce 10,880 and 19,840 view hits per rank respectively. The direct-output count is one higher on each rank.

## Evidence and limitations

A two-microbatch attention test included both projections, Q/K normalization, rotation, causal attention and backward. The 16 devices used two opposing run orders. Average time per microbatch dropped from 18.7165 to 18.3578 ms on one node and from 18.5735 to 18.1401 ms on the other. With identical synthetic inputs the Q/K/V values, packed normalization and rotation gradients, gamma gradients and one-step gamma updates matched bitwise. Attention outputs matched. End-to-end attention gradients varied. The maximum relative L2 difference in the module test was approximately 0.000628 for both the new layout versus the control and a repeat of the control.

Training used the integration snapshot including the optional short-expert correction in #24. The changes here only concern attention. Two nodes, 16 devices, BF16, 8192 tokens, TP1, PP2, EP4, microbatch 2, global batch 512, profiling disabled. Compare all steps 6 through 20 with the 100-step learning rate schedule, using the Omni FLOP count and 500 TFLOP/s per card. Use each pair's own control.

| Run | Control s/step | View s/step | View MFU | Faster steps |
|---|---:|---:|---:|---:|
| Pair A, initial adapter | 44.21840 | 44.16378 | 36.32118% | 13/15 |
| Pair B, guarded adapter | 44.89627 | 44.44840 | 36.08860% | 15/15 |

Pair A's initial adapter reached loss 0.219142 and gradient norm 223.48 at step 19. Step 20 recovered to loss 0.004758 and norm 0.55134. Expert load skew increased at the same time. Both steps remain in the result. Pair B peaked at gradient norm 5.26 in the measured window. That repeat does not rule out a quality risk. First loss and routing load summaries matched each pair's control. These short runs do not establish convergence.

Pair A repeated the guarded version at 43.86258 s/step and 36.57059% MFU. All 15 measured steps were faster than its original control. The largest measured gradient norm was 8.505 at step 13. At step 19 loss was 0.000948 and the gradient norm was 0.279. All runs above had zero allocation retries and zero OOMs. Pair A used an instrumented copy of this adapter in the repeat, with seven extra comparisons per rank confined to steps 1–5.

On 112 real training inputs, we compared the native backward twice in the control layout with one run in the new layout, holding activations, upstream gradient and softmax statistics fixed. All dK and dV values matched bitwise. dQ differed in 304,391 elements between the controls and in 306,554 between layouts out of 7,516,192,768. Mean relative L2 differences were 7.21e-6 and 7.75e-6 respectively. The comparisons cover early training only. Keep this feature opt-in pending a longer validation and review of the first run's spike.

Run the example's tests with `TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests` in this directory. The CPU cases cover both physical layouts, strided gradients, source and output storage, incompatible strides and recipe dependencies.
