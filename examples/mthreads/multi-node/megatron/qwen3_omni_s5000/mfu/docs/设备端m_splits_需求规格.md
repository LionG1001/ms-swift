# 设备端 `m_splits`：把 MFU 从 21.2% 推到 25–28% 的唯一框架层改动

> 面向 MThreads / TE（TransformerEngine）与 Megatron-MUSA 维护者。需求来自 Qwen3-Omni-30B-A3B 双机 SFT 的实测归因（2026-12-04），所有数字都有试验编号与留档路径。

## 1. 问题：每层一次 256 字节的 D2H，吃掉 15–17% 的步时

现状（Megatron Core 0.19.1 + TE 2.13.0 + MUSA，AllGather token dispatcher）：

```python
# megatron/core/transformer/moe/token_dispatcher.py:317-323 (MoEAllGatherTokenDispatcher.dispatch_postprocess)
tokens_per_expert = self.local_map.sum(dim=0).long().cpu()      # ← 主机同步
...
hidden, local_probs, mapping, _, _ = permute(
    hidden_states, self.local_map, probs=local_probs,
    num_out_tokens=tokens_per_expert.sum().item(),              # ← 又一次主机取值
    fused=self.s0_fused,
)
```

这次 `.cpu()` 的实际代价（`qwen_opt_permute_reuse.py` 内置计时，试验 r91/r92）：

| | 首段（18 层） | 末段（30 层） |
| --- | ---: | ---: |
| 单次同步 | **11.5–12.5 ms**（最大 883 ms） | **6.4 ms** |
| 每层 dispatch 的其余 Python 开销 | 0.69 ms | 0.56 ms |
| 每步同步次数（× 64 micro-batch） | 1152 | 1920 |
| **每步阻塞总时长** | **13.3 s** | **12.3 s** |

拷贝本身只有 256 字节。代价来自：`.cpu()` 在主 stream 上，必须等**此前进队的全部 kernel** 完成；于是 CPU 只能领先 GPU 约 12 ms，而每层 GPU 工作约 44 ms → **GPU 队列每层被排空一次**，跨节点传输延迟（每跳 25–50 ms）每层都被完整暴露。两段 trace 印证：步跨度 86 s 中 19% 是空转，其中 9.0 s 集中在 `Memcpy DtoH → Memcpy HtoD` 间隙（46–53 次，均 170–200 ms）。

## 2. 需求：让 grouped GEMM 接受设备端 splits

最小改动（按收益/风险排序）：

### 2.1 TE `GroupedLinear` / `general_grouped_gemm` 接受设备端 `m_splits`

```python
# 现在
m_splits: List[int]                      # host 侧 Python 列表；内部 torch.split(inp, m_splits)
# 期望
m_splits: Union[List[int], torch.Tensor]  # 传 tensor 时，走 kernel 内的 device-side offset 计算
```

要点：

1. **不要 `torch.split`**：用设备端的 `cumsum` 得到每段 offset，把逐专家 GEMM 变成一个 kernel（或一个 persistent kernel + 设备端循环）。
2. **输出形状**：`torch.split` 的替代需要"总行数"，可用设备端 `m_splits.sum()`；输出 buffer 按 `input.shape[0]` 分配即可（permute 输出的行数就是总行数，两者一致）。
3. **反向**：dgrad/wgrad 同样按设备端 offsets 切分 grad_output；wgrad 的累加目标 per-expert 权重用设备端 index 定位。
4. **兼容**：`List[int]` 路径保持现状（不改变已有行为），由调用方选择。

### 2.2 或者：给 dispatch 提供一个"无同步"的 permute

`permute_with_mask_map(..., num_out_tokens=<tensor>)`：输出行数改为设备端决定（或按上界分配、由 unpermute 的 mapping 掩盖多余行）。这样 `num_out_tokens` 也不必回主机。

两条路径满足任一，`dispatch_postprocess` 即可去掉那次 `.cpu()`。

## 3. 预期收益（实测外推）

| 项 | 数值 |
| --- | --- |
| 当前最好（r61，12/03 凌晨） | 82.11 s/步 → **21.2%** |
| 去掉每层同步（两段各 −13 / −12 s，取瓶颈段） | 步时 83 → **62–69 s** |
| 对应 MFU | **25–28%** |

旁证：数据侧并行度（r85：worker 2→8 反而慢 4%）、传输带宽（bond0 vs 400 GbE 无差别）、Python 开销（<1 ms/层）都已排除，剩下的就是这次同步与流水线等待。

## 4. 验证方法（我们这边可以直接做）

1. 合入后跑交付配置：`PP2×EP4×DP2，18/30 两段不重算，m=64（512 条/步），TCP 流水线，seccomp=unconfined`。
2. 判据：`dispatch_postprocess` 内不再出现 `.cpu()`/`.item()`；`QWEN_SYNC_STATS` 归零；步时 ≤ 70 s（MFU ≥ 25%）。
3. 正确性：loss 轨迹需与基线一致（0.437 → 0.011，10 步），`test_ace_sync.py` 式的逐位对比可用于 permute/unpermute 的输出。
4. 现成的旋钮与脚本都在交付包：`launch_pp.sh` 的 `DEEPEP_ACE`/`TITAN_PATCH`/`ZERO_BUBBLE`/`FP8` 旋钮、`probe_moe_dtoh.sh`（定位同步点）、`trace_gap_ops.py`（验证空转消失）。

## 5. 附：同样值得修的第二条 —— TE 的 fp8

实测（单卡，`probe_fp8*.py`）：

| 项 | 结果 |
| --- | --- |
| `torch._scaled_mm` fp8（4096³） | **715 TFLOP/s**，bf16 为 376（**1.9×**），数值正常 |
| TE `fp8_autocast` + `te.Linear` | 0.51×（**更慢**）且输出 **NaN** |
| TE `GroupedLinear` fp8 | 0.39× 且 NaN |
| 整模型 `--fp8_format e4m3` | 崩在 `training_musa_adaptor/patches/transformer_engine.py:676 rmsnorm_fwd`（`Float8TensorStorage` 无法转 C++ 类型） |

硬件路径是好的（mublas fp8 1.9×），坏的是 TE 的 fp8 集成。修好后按 GEMM 占步时约一半估算，步时 −20~25%，同样落在 25–28%（用 460 的 bf16 分母报，需同时声明精度变更）。

## 6. 附：其他已排除的路线（避免重复投入）

| 路线 | 实测结论 |
| --- | --- |
| DeepEP-over-ACE 分发器（`USE_DEEPEP_ACE=1`） | 能跑通，但稳态 104.5 s（比对照慢 25%）：EP4 + 每微批 8 条的小消息走 ACE A2A 不划算 |
| zero-bubble（titan `zbb_light`） | 与这版 Megatron API 不兼容（`ImportError: recv_forward`），需按 `P2PCommunicator` 重写 schedule |
| 显式虚拟流水线（`--pipeline_model_parallel_layout`） | 能跑（补丁已修 p2p dict 契约），但每卡两个虚拟块在飞 → OOM（76.9 GiB 已分配）；80 GB 不可行 |
| titan MUSA 内核补丁组 / `USE_MUSA_MOE` | 中性（84.6 / 85.2 s vs 对照 84.4 s） |
| 容量填充（`moe_pad_expert_input_to_capacity`） | 只在 A2A/flex 分发器实现，而 A2A 路径本身慢 25%，绕不通 |
| 更多 dataloader worker | 更慢（+4%） |
