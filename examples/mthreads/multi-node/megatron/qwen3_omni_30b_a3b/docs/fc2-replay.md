# Fuse weighted SwiGLU replay with its derivative

专家 FC2 的输入是加权 SwiGLU 输出。原来反向先重算一次激活，等 FC2 的输入梯度和权重梯度算完，再次读取门控、上投影和路由权重求导。将重算安排在 FC2 输入梯度之后、权重梯度之前，就可以在一次读取中生成激活和两项梯度。前向和两次矩阵乘法保持原有精度与算法。

## Dependencies

The pinned Transformer Engine grouped backward computes dgrad from weights and the incoming gradient. Wgrad is the first consumer of the checkpointed activation. Megatron releases output storage and restores the storage behind the split views on replay. The hook queues the callback on the same autograd node. A scoped wrapper invokes Megatron's original replay between GEMMs, preserving RNG handling and storage sharing.

One Triton program per row uses the original four warps, FP32 computations and casts. It materializes the value for wgrad and holds both derivatives until checkpoint backward. The saved dgrad must still be the same view. Missing or out-of-order GEMMs and a different upstream gradient raise errors. Delayed wgrad, CPU offload, bias, FP8 and graphs without a direct grouped FC2 node retain ordinary replay. Check the private callback order on backend upgrades. Holding derivatives during wgrad may raise transient memory use.

## Validation

Run in the example directory with a new WORK. Disable QWEN_FC2_REPLAY for the control and rollback. The individual branch defaults to 0.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=2 python3 -B -m unittest discover -s tests
QWEN_WEIGHTED_SWIGLU=1 QWEN_FC2_REPLAY=1 PROFILE=0 STEPS=100 bash launch_hosts.sh hostfile
```

Device microbenchmarks on two eight-card machines tested 119111, 131072 and 156767 rows. BF16 activations, input gradients and routing weight gradients were bitwise equal to the two original kernels on all 16 devices. At 131072 rows the median times across cards were 1.1531/1.1512 ms for separate kernels and 0.9118/0.9048 ms combined. Two or eight warps changed routing gradients and were excluded. Interpreter tests exercise the arithmetic in FP32 and check rejection of invalid gradients.

For integration with #6, #7, #9–12, #14 and #16–21, keep TE expert forward and synchronous paging. With BF16, PP 17/31, TP1, EP4, sequence length 8192, MBS2, GBS512 and profiling off, compare steps 6–20 of the same 100-step schedule. The first pair improved from 45.78395 to 45.55703 seconds (15/15 faster). First loss 0.43850154 and routing summaries matched. First-step gradient norms were 6.086164 and 6.086313. The new run showed a gradient spike of 12.82 at step 6 compared with 11.03 at step 7 in the control. Both declined afterwards. This is a short repeated-input test and cannot show convergence.

On each of the first eight ranks the queued, fused and joined counters must each reach 9600 over 20 steps. The 640 ordinary replays on these ranks are expected under the existing checkpoint policy. The other eight ranks each complete 19840 fusions. Treat any mismatch as invalid.

An additional instrumented three-step run sampled the first, middle and last microbatch (zero-based indices 0, 15 and 31) in every eligible layer. Each comparison evaluated both implementations on the same tensors before wgrad and checked all BF16 words through INT16 views. Across 16 ranks, all three outputs matched in 3312 comparisons spanning 434110464 rows. Timings from this run were excluded.

An S5000 short run showed a pre-clipping gradient norm of 1129.38 at step 7 and a loss of 0.183918 at step 8. The recipe has clip_grad=1.0. The gradient norm and loss declined to 0.18780 and 0.002886 at step 20. This excursion was much larger than the control. It is unresolved. Keep the standalone switch off by default and monitor gradient norms and losses during qualification.

On a separate pair of S5000 nodes, the mean improved from 45.05428 to 44.71503 seconds per step (35.6033% to 35.8734% at 500 TFLOP/s per device), with 15 of 15 steps faster. Initial loss 0.43760991 and routing summaries matched. Initial gradient norms were 5.862941 and 5.862962. Sampled peaks were 78793 and 79585 MiB. All ranks finished with the expected counters and no OOM or allocation retries.

To investigate the excursion, a separate instrumented run repeated all eligible activations and both derivatives at steps 6–8 on the first machine pair. All 35328 full-tensor triplets (4630511616 rows) matched bitwise. At all 94208 eligible FC2 calls over eight steps, the first nonempty wgrad input pointed at the actual replay buffer. The step 7 norm was 11.16. This checks the local arithmetic and input storage, without explaining the outlier in a separate training trajectory.

A repeat with the same package and options on the S5000 nodes averaged 44.78395 s and 35.8182% (15/15 faster against the same control). Peak gradient norm was 13.08892. Step 20 loss was 0.00239006. Treat the earlier spike as an open numerical risk.
