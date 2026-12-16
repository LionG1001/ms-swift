# Keep expert weights contiguous for backward and preserve forward GEMM order

## Why copies show up during backward

Megatron can place the 32 local expert parameters at descending addresses in a contiguous buffer. Transformer Engine accepts a list of weights. The MATE input-gradient GEMM needs a dense three-dimensional view. A negative stride cannot represent this list in PyTorch, so the baseline copies 192 MiB for FC1 and 96 MiB for FC2 on each eligible backward call. The parameter data itself has not changed between microbatches.

## Match rows to weights

The [layer hook](../scripts/qwen_physical_ep.py) checks both bias-free projections together in this BF16 recipe. Both groups must have the expected shapes and be contiguous when read in reverse. FP8, warmup and incompatible layouts keep the usual order. The choice is fixed per layer, including checkpoint replay and concurrent microbatches.

For logical slot e, the physical slot is 31 − e. Reverse the list handed to each grouped linear and the vector of segment lengths. The [compact row map](../scripts/qwen_compact_permutation.py) uses that same physical slot when computing the exclusive offset of a segment. It keeps token order within each segment and the logical slot order used for summation. The router, parameter registration, DDP buffers and optimizer ownership stay in place. There is no fixed list of frequent experts.

The layout follows `QWEN_EP_FANOUT` by default. For the EP4 recipe use `QWEN_EP_FANOUT=1` with compact permutation and local route packets. Use `QWEN_EP_FANOUT=0` to revert the peer exchange and physical layout together. Compare against the fanout parent to isolate the layout. Without fanout the layout remains off. When combining it with split reuse and adaptive placement, record traffic in logical order before reversing counts, and reverse the corresponding device splits before publishing them to the cache.

## Preserve the logical forward order

The Transformer Engine (TE) autograd function receives the physical views and saves them for backward. Inside the eligible BF16 forward only, the hook passes the weight and input lists to TE's grouped GEMM in logical order. It splits the existing output buffer at the physical segment boundaries and passes those views in the same logical order as the inputs. TE writes directly to the correct rows. No activation or parameter copy is needed. The hook restores its context on return or exception. Backward keeps the physical order for both MATE gradient kernels.

Check that `logical_forward` and `weight_views` in the `QWEN_PHYSICAL_EP` log match and are positive. A layer with incompatible weights retains the standard layout. If a selected layer unexpectedly requests a different GEMM contract, execution stops before writing the output.

## Numerical checks on two eight-device S5000 hosts

We compared the first training microbatch across 352 eligible layer and rank pairs. For each projection we held the input and weights fixed, including a fresh logical reference when the FC2 input had changed. In the original implementation, 230 FC1 and 196 FC2 outputs differed from the reference. Restoring the logical GEMM order with explicit output views reduced both counts to zero. The input and weight gradients also matched in 128 comparisons each with fixed upstream gradients.

An independent EP4 replay on each host used checkpoint weights from layer 3 or 20 (one-based), generated inputs and two outstanding microbatches. Four routing tensors, 69 output and gradient tensors, and 65 cloned FP32 AdamW updates matched bit for bit. This check covers an isolated MoE layer with a local optimizer.

During three training steps we sampled each eligible projection once per step for each direction, including the second weight-gradient accumulation. Each comparison used the current training tensors and a logical-order reference. All 6,336 tensor comparisons matched byte for byte (352 layer and rank pairs × 2 projections × 3 directions × 3 steps).

In a separate three-step training run without comparison hooks, the initial loss matched both controls at 0.43760991. Gradient norms were 5.86291504 with the fix and 5.86291218 and 5.86276293 for the controls. Independent runs diverged after the first update, including the controls. At step 3 the corrected run had a gradient norm of 3.51329 compared with 3.08672 and 3.10175. These tests establish agreement for sampled projections. Full training reproducibility and convergence remain open.

## Short training comparison with the forward fix

Both runs used the same code, two S5000 hosts with eight devices each, BF16, PP2 (17/31), TP1, EP4, sequence length 8192, global batch 512 and microbatch 2. The integration enabled split reuse, flat Q/K backward, peer fanout, fused reduction and adaptive placement. The measurement used a layout-only override before the layout became part of the fanout recipe. We used TE for the forward pass and MATE for backward. We stopped after 20 steps of the 100-step cosine schedule and used 500 TFLOP/s per device.

| Layout | Mean seconds, steps 6–20 | MFU | Initial loss | Initial gradient norm | Mean loss, steps 6–20 | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logical | 46.7807 | 34.2893% | 0.43760991 | 5.86262 | 0.008935 | 0.004144 |
| Physical with logical forward | 46.4689 | 34.5195% | 0.43760991 | 5.86283 | 0.009093 | 0.002890 |

The corrected run was faster in all 15 measured steps and gained 0.67% in throughput. Every rank completed both runs without allocation retries or OOMs. The training curves diverged after the first update. The corrected gradient norm rose to 5.2961 on step 12 and fell to 0.2869 on step 13. One run pair does not establish convergence or downstream accuracy. Repeat the 100-step evaluation when combining changes. An alternative forward kernel that bypasses TE requires its own numerical checks.

## Historical measurements before the forward fix

The following 100-step results used the earlier forward implementation on a different pair of hosts. Its initial loss changed from 0.43850154 to 0.44077703 and the gradient norm from 6.08594 to 8.25694. Measure throughput again with the corrected implementation before attributing any gain to it.

Two hosts each ran eight MUSA devices with PP2 (17 and 31 layers), TP1, EP4, length 8192, microbatch 2 and global batch 512. Audio and language trained in BF16 with the vision tower and aligner frozen. Profiling was disabled. The denominator is 500 TFLOP/s per device. Both arms include split reuse, flat Q/K backward, peer fanout, fused reduction and adaptive placement. The second adaptive run serves as the exact parent for both storage-order runs.

| Layout | Steps 6–100 s | MFU | Last 20 s | Last 20 MFU | Sampled peaks per host MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logical | 47.584 | 33.711% | 47.593 | 33.704% | 78,663 / 79,453 |
| Logical repeat | 47.518 | 33.758% | 47.539 | 33.743% | 78,571 / 79,594 |
| Physical | 47.046 | 34.096% | 47.110 | 34.049% | 78,523 / 79,435 |
| Physical repeat | 46.891 | 34.209% | 46.931 | 34.180% | 78,581 / 79,415 |

The slower candidate beat the faster control by 0.472 s per step or 1.00% in throughput. Each candidate beat that control in all 19 paired five-step blocks. This comparison includes warmup layers that stay in logical order. In each projection the number of input-gradient weight reversals per rank fell from 54,400 or 99,200 to 6,400 over 100 steps.

All 16 ranks completed 100 steps without allocator retries or OOMs. Both nodes exited successfully. Loss and gradient norms remained finite. Final loss / gradient norm pairs were 0.00029694 / 0.018702 and 0.00041406 / 0.017016. Two repetitions on this workload do not establish the same gain for other inputs.

## 中文摘要

两组专家投影都满足连续布局时，按实际存储顺序读取权重，并把行数和分段偏移同步调整。逻辑专家编号和参数注册顺序保留。与修改 DDP 参数登记顺序的方案解决同一类拷贝开销，不能重复计算收益。

修复后，前向分组矩阵乘按逻辑专家顺序调用，直接写入物理顺序的输出切片。反向仍按物理顺序读取连续权重。在同输入逐投影对照中，FC1 和 FC2 出现差异的组数分别从 230/352 和 196/352 降至 0/352。修复版按百步日程跑前 20 步，第 6–20 步 MFU 从 34.2893% 提升到 34.5195%。上表的百步 MFU 对应修复前的版本。连续布局随 EP4 fanout 自动选择，可设置 `QWEN_EP_FANOUT=0` 一起关闭。长期收敛和下游精度仍需验证。
