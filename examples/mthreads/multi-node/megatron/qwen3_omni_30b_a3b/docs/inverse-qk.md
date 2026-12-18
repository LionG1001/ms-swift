# Fuse the inverse rotary transform with Q/K RMSNorm backward

The head-major attention implementation produces Q and K gradients in BHSD storage. In the original paired path each inverse rotation first writes a sequence-major gradient, which the normalization backward immediately reads. With two 8192-token sequences and 32 query plus four key heads the intermediate writes total 144 MiB per layer. The fused kernel reads both halves from the head-major views, performs the inverse rotation in registers and writes the corresponding sections of the 5120-wide interleaved projection gradient. The V section is copied separately.

## Numerical contract

* The same projection helper splits the input and calls TE RMSNorm for forward. Keep TE's saved FP32 inverse RMS. Replacing forward normalization with a differently ordered sum of squares changed BF16 outputs on four sets of probes.
* Each rotary product and the sum still round to BF16. Join the two halves back into a 128-element row before computing the RMSNorm dot product. Keep the same 32-row partial sums, four warps and final FP32 sum for each scale gradient. Disable FP fusion.
* The adapter operates on training layers with one shared fixed frequency tensor and unmodified Q/K/V. Outside the supported shape or inference conditions the ordinary path handles rotation. Once this path has produced a rotated projection it checks tensor identity, frequency identity and version, then suppresses the duplicate rotation at the matching attention call. An unexpected consumer raises an error.
* During the first eight backward calls per rank compare the packed QKV gradients, FP32 partials and both final BF16 weight gradients against separate kernels on identical upstream gradients. These checks cover the local transformation. They do not establish convergence or eliminate nondeterminism in the upstream attention backward.

## Enable and roll back

Use the parent head-major layout on the pinned BF16 PP2 EP4 example. Run in a fresh WORK and use a common learning-rate schedule. All settings except QWEN_PACKED_ROTARY should remain the same for control and candidate.

```bash
export QWEN_FLASH_DIRECT_BWD=1 QWEN_FLASH_DIRECT_OUTPUT=1
export QWEN_MROPE=1 QWEN_MROPE_BATCH_FIRST=1 QWEN_MROPE_PAIRED=1 QWEN_MROPE_PAIRED_BLOCK=2048
export QWEN_ATTENTION_BHSD=1 QWEN_PACKED_ROTARY=1
bash launch_hosts.sh hostfile
```

Set QWEN_PACKED_ROTARY to 0 for the original two-kernel backward. Confirm QWEN_FUSED_QK_PASS on all ranks. For N training steps with 17/31 layers, check 544N and 992N QWEN_FUSED_QK backward hits respectively. Each count must match both packed_rotary and consumed in the QWEN_FLAT_QK_BACKWARD summary. Require zero retries and zero OOM on each rank.

Run the unit tests in the example directory with OMP_NUM_THREADS=2 TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests. The CPU interpreter exercises the separate and fused gradients at a reduced sequence length. Full-size GPU probes are necessary to validate the device reduction order.
