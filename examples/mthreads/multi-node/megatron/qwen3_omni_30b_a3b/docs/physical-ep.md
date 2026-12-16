# Run grouped expert projections in storage order

## Why copies show up during backward

Megatron can place the 32 local expert parameters at descending addresses in a contiguous buffer. Transformer Engine accepts a list of weights. The MATE input-gradient GEMM needs a dense three-dimensional view. A negative stride cannot represent this list in PyTorch, so the baseline copies 192 MiB for FC1 and 96 MiB for FC2 on each eligible backward call. The parameter data itself has not changed between microbatches.

## Match rows to weights

The [layer hook](../scripts/qwen_physical_ep.py) checks both bias-free projections together in this BF16 recipe. Both groups must have the expected shapes and be contiguous when read in reverse. FP8, warmup and incompatible layouts keep the usual order. The choice is fixed per layer, including checkpoint replay and concurrent microbatches.

For logical slot e, the physical slot is 31 − e. Reverse the list handed to each grouped linear and the vector of segment lengths. The [compact row map](../scripts/qwen_compact_permutation.py) uses that same physical slot when computing the exclusive offset of a segment. It keeps token order within each segment and the logical slot order used for summation. The router, parameter registration, DDP buffers and optimizer ownership stay in place. There is no fixed list of frequent experts.

The option is off by default. Enable QWEN_PHYSICAL_EP=1 together with QWEN_EP_FANOUT=1 and the compact local packet path. This change targets the fanout branch. When combining it with split reuse and adaptive placement, record traffic in logical order before reversing counts, and reverse the corresponding device splits before publishing them to the cache.

## Numerical checks

An eight-device replay on each host used two outstanding microbatches and compared four routing tensors, 69 outputs and gradients, and 65 cloned AdamW updates. These synthetic cases matched bit for bit.

That result does not extend to the full model. We also ran both forward paths on the same first training microbatch. In 352 eligible layer and rank pairs, FC1 inputs matched after restoring the original segment order. FC1 outputs differed in 230 pairs, with maximum relative L2 error 6.25e-6 or less. The largest relative L2 difference at the layer output was 3.65e-5 or less. Changing grouped GEMM order can affect rounding. These differences can accumulate through routing and optimization. In the first comparison the initial loss changed from 0.43850154 to 0.44077703 and the gradient norm from 6.08594 to 8.25694. Validate convergence and downstream quality before using this for training.

## Two-host measurements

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

两轮百步为 34.096% 和 34.209% MFU，较慢候选比最快对照提升吞吐 1.00%。合成回放逐位一致，真实输入的分组矩阵乘存在舍入差异，首步梯度范数从约 6.09 变为 8.26。默认关闭，上线前仍需验证收敛和任务精度。
