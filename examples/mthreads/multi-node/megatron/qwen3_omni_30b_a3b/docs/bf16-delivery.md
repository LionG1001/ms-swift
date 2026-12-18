# Qwen3-Omni BF16 delivery recipe

## Run from the example directory

Use a fresh shell and a shared working directory. Configure the two hosts and input paths as described in the [launcher guide](../README.md). Use the pinned training image and a build of MATE containing the verified causal backward binary. The launcher starts one supervisor per node. The Docker path starts both containers over SSH. The Pod path uses the prepared containers.

```bash
bash launch_hosts.sh --check hostfile
bash launch_hosts.sh hostfile
```

The host preset applies to 2 × 8 S5000, TP1, EP4, PP2 (17/31), DP8, BF16, sequence length 8192, microbatch 2 and global batch 512. It selects the mixed MATE/TE expert forward and keeps native WORLD P2P. Compile for mp_31. The regular arena uses OMNI_PUSH_ROWS=1. The second stage separately builds OMNI_EP_ROWS=2048 without push. Attention delta uses -O3, EP4 and EDP use -O2. Stage the entire scripts directory including the four .muh headers.

The host defaults override the isolated settings documented by individual components. Existing environment overrides still apply. Use a clean shell for comparisons. An explicit TE backend or an incompatible shape skips the combined preset. To return to the independent defaults, run `OMNI_BF16_DELIVERY=0 bash launch_hosts.sh hostfile` in a fresh shell. This disables the preset only. To reproduce a specific older result, use its full source revision and inputs. Keep a 100-step cosine schedule for both 20-step screening and 100-step acceptance.

## Device selection and diagnostics

The recipe queries MATE once per device and logs `QWEN_MPS`. Persistent causal FA requests the physical MP count (56 or 60) and keeps the kernel digest and launch bounds checks. Local expert scheduling uses [seven or five bins](omni-slots.md), respectively. The compiler target remains `mp_31`.

Extra warmup comparisons default to off. To run the original comparisons on both hosts, use a new work directory and run

```bash
QWEN_VERIFY_WARMUP=1 STEPS=20 bash launch_hosts.sh hostfile
```

Check `trial.env` on the shared mount. With verification enabled, the combined host preset defaults to `QWEN_CHECK_SMALL_EXPERTS=128` and accepts a smaller limit. A zero limit skips those first projections. Promoted layers still receive their separate checks. Disabling warmup verification sets the effective limit to zero even when a previous run exported a positive value.

The extra work includes audio and convolution references, attention and normalization replays, full logical TE projections, expert permutations, EP4 and EDP2 reference traffic, Adam payload comparisons and the final dense attention replay captured from the first microbatch. These can require large temporary buffers. Both modes keep TE correction for small experts, promotion, routing and reduction calibration, packet and fold accounting, IPC timeout checks, stream dependencies and staged optimizer restoration. The first four ordinary folds still precede fused execution. The separate `QWEN_VERIFY_GATHER` diagnostic remains off by default.

For a new device, record the MP count, first-step peak memory, all rank retry and OOM counters and steps 6–20. Check the same configuration with diagnostics enabled when memory permits. The historical measurements below predate this change.

## Review and dependency order

Start from the delivery branch. #35 brings the previously merged child branches for #10, #12 and #14 into the existing #5, #6, #7, #9 and #11 history. Review #16 through #34 in the order below. Keep #23 and #31 out of this recipe. Review the isolated components #36 through #49 and the last integration commit separately. The last commit provides shared call sites, default settings and tests. Use merge commits to retain ancestry. Retarget child reviews to the delivery branch after their parent lands. Check the remaining diff before merging. Do not merge the aggregate review first.

| PR | Main implementation | Effective settings | Check or notes |
|---|---|---|---|
| [#5](https://github.com/LionG1001/ms-swift/pull/5) | launch_hosts.sh, run_node.sh | `STEPS=100` `PROFILE=0` `DEVICE_TFLOPS=500` `MICRO_BATCH=2` `GLOBAL_BATCH=512` | PP2 17/31 · WORLD P2P |
| [#6](https://github.com/LionG1001/ms-swift/pull/6) | qwen_mate_splits.py | `QWEN_MATE_WGRAD=1` `QWEN_MATE_DGRAD=1` | device splits |
| [#7](https://github.com/LionG1001/ms-swift/pull/7) | qwen_flat_qk.py | automatic on supported inputs | direct Q/K gradients |
| [#9](https://github.com/LionG1001/ms-swift/pull/9) | qwen_ep_fanout.mu | `QWEN_EP_FANOUT=1` | EP4 peer traffic |
| [#10](https://github.com/LionG1001/ms-swift/pull/10) | qwen_ep_fanout.py | automatic on supported inputs | ordered BF16 fold, via #35 |
| [#11](https://github.com/LionG1001/ms-swift/pull/11) | qwen_adaptive_ep.py | `QWEN_EXPERT_PLACEMENT=1` | logical traffic and ownership |
| [#12](https://github.com/LionG1001/ms-swift/pull/12) | qwen_physical_ep.py | automatic on supported inputs | physical weight views, via #35 |
| [#14](https://github.com/LionG1001/ms-swift/pull/14) | qwen_mate_wgrad.py | `QWEN_EXPERT_FORWARD=mate` | use with #24, via #35 |
| [#16](https://github.com/LionG1001/ms-swift/pull/16) | qwen_compact_permutation.py | `QWEN_EARLY_MAP=1` | prefix generation |
| [#17](https://github.com/LionG1001/ms-swift/pull/17) | qwen_mrope.py | `QWEN_MROPE_BATCH_FIRST=1` | rotary strides |
| [#18](https://github.com/LionG1001/ms-swift/pull/18) | qwen_frozen_vision_placeholder.py | `QWEN_FROZEN_VISION_PLACEHOLDER=1` | frozen vision cache |
| [#19](https://github.com/LionG1001/ms-swift/pull/19) | qwen_wide_norm.py | `QWEN_WIDE_NORM=1` | RMSNorm gradients |
| [#20](https://github.com/LionG1001/ms-swift/pull/20) | qwen_one_gather.py | `QWEN_ONE_GATHER=1` | one gather per bucket |
| [#21](https://github.com/LionG1001/ms-swift/pull/21) | qwen_local_route_packets.py | `QWEN_COUNTS_FIRST=1` | reversed counts |
| [#22](https://github.com/LionG1001/ms-swift/pull/22) | qwen_fc2_replay.py | `QWEN_FC2_REPLAY=1` | FC2 replay |
| [#24](https://github.com/LionG1001/ms-swift/pull/24) | qwen_physical_ep.py | `QWEN_TE_SMALL_EXPERTS=1` | optional hybrid checks with `QWEN_VERIFY_WARMUP=1` |
| [#25](https://github.com/LionG1001/ms-swift/pull/25) | qwen_flat_qk.py | `QWEN_ATTENTION_BHSD=1` | BHSD layout |
| [#26](https://github.com/LionG1001/ms-swift/pull/26) | qwen_qk_rotate.py | `QWEN_PACKED_ROTARY=1` | paired rotation |
| [#27](https://github.com/LionG1001/ms-swift/pull/27) | qwen_local_route_packets.py | `QWEN_ROUTE_IPC=1` | route packet generation |
| [#29](https://github.com/LionG1001/ms-swift/pull/29) | qwen_ep_fanout.py | `QWEN_SELF_ROWS=1` | local input read |
| [#30](https://github.com/LionG1001/ms-swift/pull/30) | qwen_ep_fanout.mu | `QWEN_SKIP_EMPTY_FOLD=1` | positive zero for missing peers |
| [#32](https://github.com/LionG1001/ms-swift/pull/32) | qwen_last_layer.py, qwen_last_fa.py, qwen_last_plan.py | `QWEN_LAST_COMPACT=1` `QWEN_LAST_SPARSE_BWD=1` | compact queries, full K/V |
| [#33](https://github.com/LionG1001/ms-swift/pull/33) | qwen_ep_fanout.mu | `QWEN_PUSH_ROWS=1` | regular buffers only |
| [#34](https://github.com/LionG1001/ms-swift/pull/34) | qwen_audio_boundaries.py | `QWEN_AUDIO_BOUNDARIES=1` | audio lengths |
| [#36](https://github.com/LionG1001/ms-swift/pull/36) | qwen_audio_stem_checkpoint.py, s5000_megatron_callback.py | `QWEN_FIRST_CONV_NHWC=1` | [first-conv](omni-first-conv.md) |
| [#37](https://github.com/LionG1001/ms-swift/pull/37) | qwen_forward_splits.py | `QWEN_FORWARD_SPLITS=1` | [forward-splits](omni-forward-splits.md) |
| [#38](https://github.com/LionG1001/ms-swift/pull/38) | qwen_slot_plan.py, qwen_slot_runtime.py | `QWEN_SLOT_BALANCE=1` | [slots](omni-slots.md) |
| [#39](https://github.com/LionG1001/ms-swift/pull/39) | qwen_joint_delta.mu, qwen_joint_fa.py | `QWEN_JOINT_FA=1` | [joint-fa](omni-joint-fa.md) |
| [#40](https://github.com/LionG1001/ms-swift/pull/40) | qwen_optimizer_state_paging.py | `QWEN_EARLY_EVICT=1` | [early-evict](omni-early-evict.md) |
| [#41](https://github.com/LionG1001/ms-swift/pull/41) | qwen_residual.py, qwen_residual_rows.py | `QWEN_RESIDUAL=1` | [residual](omni-residual.md) |
| [#42](https://github.com/LionG1001/ms-swift/pull/42) | qwen_promote.py | `QWEN_PROMOTE_WARMUP=1` | [promote](omni-promote.md) |
| [#43](https://github.com/LionG1001/ms-swift/pull/43) | qwen_dot_pack.muh | `QWEN_DOT_PACK=1` | [dot-pack](omni-dot-pack.md) |
| [#44](https://github.com/LionG1001/ms-swift/pull/44) | qwen_edp2.mu, qwen_edp2.py, qwen_edp_bind.py | `QWEN_EDP2_RELAY=1` | [edp](omni-edp.md) |
| [#45](https://github.com/LionG1001/ms-swift/pull/45) | qwen_staged_return.py | `QWEN_STAGED_RETURN=1` | [staged-return](omni-staged-return.md) |
| [#46](https://github.com/LionG1001/ms-swift/pull/46) | qwen_route_join.muh, qwen_route_join.py | `QWEN_ROUTE_JOIN=1` | [route-join](omni-route-join.md) |
| [#47](https://github.com/LionG1001/ms-swift/pull/47) | qwen_fold_residual.muh, qwen_fold_residual.py | `QWEN_FOLD_RESIDUAL=1` | [fold-residual](omni-fold-residual.md) |
| [#48](https://github.com/LionG1001/ms-swift/pull/48) | qwen_prepack.py | `QWEN_PREPACK=1` | [prepack](omni-prepack.md) |
| [#49](https://github.com/LionG1001/ms-swift/pull/49) | qwen_sum_grid.muh | `QWEN_EP_SUM_BLOCKS=192` | [sum-grid](omni-sum-grid.md) |

## Acceptance boundaries

Use the original 8192-token audio fixture with 907 supervised positions. Save trial.env, source.sha256, both training logs and all 16 rank records. Reject missing ranks, OOMs and allocator retries. Report mean elapsed time for steps 6–100 and 81–100 with profiling off. Use 8,020,402,651,791,360 model FLOPs per GPU per step and 500 TFLOP/s per GPU. The Omni callback counts audio work. The default Megatron text model estimate differs. Deducting the skipped final-block work reduces the numerator by 90,919,625,818,112 FLOPs.

The source experiment trained for 100 steps, averaging 40.018464 seconds and 40.08351% fixed MFU over steps 6–100, with 40.07332% over the final 20. Deducting skipped work gives 39.62912% over steps 6–100. Supervised forward replay was bitwise equal. Full dQ, dK and dV gradients were not bitwise equal. Repeated synthetic examples cannot establish convergence.

The delivery tree has local CPU tests and a two-role launch replay with real kernel compilation. It has no new GPU throughput claim. It retains the reviewed qwen_last_* names and stricter causal-mask checks from #32, including a check on each supplied mask. This may affect timing. Audio installation is idempotent. Only one compact module family is registered. Set `QWEN_VERIFY_WARMUP=1` to reproduce the historical kernel and split comparisons. Per-rank counters stay enabled.
