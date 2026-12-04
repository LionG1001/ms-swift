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

## 2.3 好消息：不必等 TE —— PyTorch 自带设备端 offsets 的 grouped GEMM

单卡实测（`probe_grouped_mm.py`，S5000）：

| 项 | 结果 |
| --- | --- |
| `torch._grouped_mm(a, b, offs=<int32 device tensor>)` | **可用**，返回 `[total_pairs, out]` |
| 数值 | 与逐专家循环 `max\|diff\| = 0.00000`（完全一致） |
| 性能（T=16384, E=32, K=2048, N=1408，即本模型的真实形状） | **0.85 ms** vs TE `GroupedLinear`（host splits）**0.79 ms** —— 基本持平 |
| `torch._scaled_grouped_mm` | 也存在（fp8 版） |

也就是说 **Megatron 侧完全可以自己把专家 GEMM 换成 `torch._grouped_mm` + 设备端 `offs = cumsum(counts)`**，不需要 TE 改 API。剩下的唯一障碍是 permute 的 `num_out_tokens`（见下）。

## 2.4 permute 的 `num_out_tokens`：用上界规避，代价可算

`moe_utils.permute(..., fused=True)` 最终调用 `fused_permute_with_probs(tokens, probs, routing_map, num_out_tokens=int)`；非 fused 的 argsort 分支同样是 `flat_sorted[:num_out_tokens]`。两条路都需要一个主机整数。

规避办法：**传上界**（`num_out_tokens = num_tokens × topk`，静态整数）。语义上安全，因为：

- argsort 把路由为 True 的项排在前面，多出来的行是 `sorted_indices = flat_sorted[:upper] % num_tokens` 指向 token 0 的**填充行**，其 `permuted_probs = flat_probs[flat_sorted]` 为 **0**；
- 真实 pair 都在前 `total` 行；`_grouped_mm` 的 `offs = cumsum(counts)` 之和等于 `total`，因此 GEMM **只读前 `total` 行**，填充行不参与计算；
- unpermute 用 `row_id_map` 散回，填充行的概率为 0，对结果无影响。

代价：上界是实际的约 4 倍（每 token top-8、EP4 下平均 2 个本地专家 → 实际 ≈ 16384 行，上界 65536 行），即 `index_select`/unpermute 各多搬 ~200 MB/层。按 ~25 GB/s 估约 +8 ms/层，而同步省 12 ms/层 —— **净收益取决于两者谁占优，必须实测**。若上界改为"平均值的 1.25 倍"则代价可忽略，但存在溢出风险（需要设备端校验 + 兜底，属于工程实现细节）。

因此建议的实现顺序（我们可以自己做，只需 MThreads 确认 API 语义）：

1. `qwen_grouped_mm.py`：把 `GroupedMLP` 的专家 GEMM 换成 `torch._grouped_mm`，`offs` 由设备端 `local_map.sum(0, dtype=int32)` 的 `cumsum` 给出（**去掉一次主机同步**）。
2. 同一补丁里把 `dispatch_postprocess` 的 `num_out_tokens` 改为静态上界（去掉第二次同步），并在步末用一次异步校验 `total <= upper`（不在关键路径上）。
3. A/B 判据：步时 83 → 目标 ≤ 70 s；loss 轨迹与基线一致（10 步 0.437 → 0.011）。
## 3. 预期收益（实测外推）

| 项 | 数值 |
| --- | --- |
| 当前最好（r61，12/03 凌晨） | 82.11 s/步 → **21.2%** |
| 去掉每层同步（两段各 −13 / −12 s，取瓶颈段） | 步时 83 → **62–69 s** |
| 对应 MFU | **25–28%** |

旁证：数据侧并行度（r85：worker 2→8 反而慢 4%）、传输带宽（bond0 vs 400 GbE 无差别）、Python 开销（<1 ms/层）都已排除，剩下的就是这次同步与流水线等待。

## 2.5 TE 侧的确切改动点（给 TE/Megatron 维护者）

调用链与必须改的位置（Megatron Core 0.19.1 + TE 2.13.0，本镜像路径）：

| 层 | 文件:行 | 现在的做法 | 需要的改动 |
| --- | --- | --- | --- |
| Megatron 封装 | `megatron/core/extensions/transformer_engine.py:~2428` `GroupedLinear.forward(x, m_splits)` | 直接把 `m_splits` 转给 TE | 允许 `m_splits` 为设备张量（不做任何主机转换） |
| TE 前向 | `transformer_engine/pytorch/module/grouped_linear.py:102` | `num_gemms = len(m_splits)` | 用 `m_splits.numel()`（设备张量的 shape 是静态的，不触发同步） |
| TE 前向切分 | 同上 `:162` | `torch.split(inp_view, m_splits)` | 改成按设备端 `cumsum` 得到的 offsets 传进 kernel（或用一次 kernel 完成逐专家切分） |
| TE 反向切分 | 同上 `:343 / :369` | `torch.split(grad_output_view, ctx.m_splits)` | 同上（保存设备张量到 `ctx`） |
| TE 反向 wgrad | 同上 `:402 / :419` | per-expert GEMM 循环累加到 `main_grad` | 需要"分组 wgrad"kernel：输入按设备 offsets 分组、累加到每个专家的 `[K,N]`；`torch._grouped_mm` 目前只支持"分组 M 维"，不支持分组 wgrad，这是唯一需要新 kernel 的地方 |
| 分发器 | `megatron/core/transformer/moe/token_dispatcher.py:317` | `self.local_map.sum(dim=0).long().cpu()` | 改成设备端 `sum(dtype=int32)`，不再 `.cpu()` |
| permute | `megatron/core/transformer/moe/moe_utils.py:414`（fused 分支）/ `:455`（argsort 分支） | `num_out_tokens` 为主机整数 | 传静态上界（见 2.4）或改成设备端 |

**关键约束**：`m_splits` 现在必须是主机侧，因为 TE 的 `len()` 与 `torch.split()` 都要读值；`torch.split` 接受 CPU 张量但仍在主机侧。所以最低限度要改的是 **TE 的 `_GroupedLinear` 前向/反向**（`grouped_linear.py`），Megatron 侧只需允许传设备张量。

**wgrad 是新 kernel 的唯一硬需求**：`torch._grouped_mm` 的分组在 M 维（每个专家的 token 段），而权重梯度是"每个专家各自的 `[K,N]` 累加"，属于另一类分组 GEMM。可行的替代：分组 wgrad 用 `torch.bmm` 对每个专家的 `[cap_i, K]ᵀ @ [cap_i, N]` 求，但需要等长分段（要 padding，浪费计算）。这一块建议由 kernel 团队实现，或由 MThreads 提供"带设备 offsets 的分组 wgrad"。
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

## 7. 实测补充（12/04）：为什么必须由 TE 改，而不是我们自己写 kernel

| 事实 | 数据 | 含义 |
| --- | --- | --- |
| TE `GroupedLinear` 的实际算力 | fc1 形状（65536 行 × K2048 × N1536）**1.56 ms = 264 TFLOP/s** | 内核本身很好（峰值的 57%），不是性能问题所在 |
| `torch._grouped_mm`（设备 offsets + 自带 autograd） | 空队列主机 0.41 ms；**深队列 67 ms** | 它内部仍要读分段信息 → 自己就是一次主机同步，绕不过去 |
| Triton 自写分组 GEMM（朴素实现） | **5 TFLOP/s（84 ms）**，且分块跨越专家段时结果错 | 要追平 TE 需要 padding 对齐的分段 + 专门的 tiling，属一天以上的工程量，且上限也只是 TE 的水平 |
| Triton 分组 wgrad（变长分段） | 1.74 ms vs 逐专家 mublas 4.84 ms | 唯一自研能赢的一项（分组收缩），但前向/dgrad 替不掉 TE |

**结论**：正确的最小改动是让 TE 的 `_GroupedLinear` 前向/反向接受**设备端 `m_splits`**（内部用设备端 cumsum 得到的偏移，而不是 `torch.split`），这样 TE 自己的 264 TFLOP/s 内核不动，只把"读分段大小"从左到右从主机挪到设备。改动位置已在 §2.5 列出。