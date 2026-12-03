# 从 13% 到 21%：Qwen3-Omni 在 MUSA S5000 上的 MFU 优化课

> 一份从 0 到 1 的教案，也是一次内部分享。讲的是：怎样把一个"能跑但慢"的训练任务，一步一步做成"跑得快"，以及每一步当时是怎么想、怎么处理、怎么实现的。
>
> 真实数据来自 2026-11-27 ~ 12-03 的 97 个试验，全部留档。文中每个数字都能在 `优化实验记录.md` 和 `实验记录/` 里找到出处。

---

## 写在前面

**适合谁**：刚接触大模型训练、国产加速卡（MUSA）或性能优化的同学。不需要你懂 Megatron 的源码，但要会看 Python，知道"显存""梯度""All-Reduce"这些词大概是什么。

**你会学到什么**：

1. MFU 是什么、怎么算、为什么口径比数字更重要；
2. 一套可复用的优化方法：复现 → 归因 → 假设 → 探针 → A/B → 判定 → 留档；
3. 单机 8 卡从 13.0% 做到 15.7% 的全部细节（显存墙、通信不能重叠、拷贝引擎）；
4. 双机 16 卡从 15.7% 做到 21.2% 的全部细节（流水线并行、TCP 传输、显存账、切层）；
5. 两个"意外收获"：Docker 的 seccomp 让 CPU 慢了 3–4%，Megatron 在非首段流水线上偷偷关了分桶；
6. 怎么把一堆脚本变成一个能交付的镜像和文档包；
7. 什么时候该停：识别"上限"，把剩余空间量化后移交给 kernel 团队。

**怎么用**：当课程读，每课末尾有练习；当分享讲，第六部分和第 23 课是总结；当手册查，附录 B 是命令速查。

**课程地图**：

| 部分 | 课 | 一句话 |
| --- | --- | --- |
| 一 基础 | 1–3 | MFU、硬件栈、并行策略 |
| 二 方法 | 4–6 | 复现、看 trace、假设-探针-A/B 循环 |
| 三 单机 | 7–11 | 13.0% → 15.7%，显存墙与拷贝引擎 |
| 四 多机 | 12–19 | 15.7% → 21.2%，流水线、TCP、seccomp、正确性 |
| 五 交付 | 20–21 | 镜像化与文档 |
| 六 展望 | 22–23 | 剩余空间与带走的方法 |

**成绩单（先看结果）**：

| 阶段 | 配置 | 步时 | MFU |
| --- | --- | ---: | ---: |
| 起点 | 单机 8 卡，11/27 基线脚本 | 4.20 s / 8 条 | 13.0% |
| 11/27 最快候选 | 单机，融合 permute + 参数 overlap | 3.63 s | 15.0% |
| 单机最佳 | + 拷贝引擎同步（ACE） | 3.46 s | **15.7%** |
| 双机首版 | PP2×EP4，22/26 窗口化重算 | 25.3 s / 128 条 | 17.3% |
| 双机 | 两段不重算 18/30，m=32 | 43.6 s / 256 条 | 19.9% |
| 双机 | m=64 | 85.6 s / 512 条 | 20.4% |
| **双机最佳** | + `seccomp=unconfined` | **82.1 s / 512 条** | **21.2%** |

---

# 第一部分 基础课

## 第 1 课 问题是什么：训练吞吐与 MFU

**学习目标**：会算 MFU，知道它的分子分母各是什么，理解为什么"口径"决定数字能不能比。

### 1.1 我们在优化什么

训练一个大模型，每一"步"（step）要做：前向算 loss、反向算梯度、优化器更新参数。我们关心的是**每秒能训练多少 token**。但不同模型、不同卡之间比较"每秒 token"没有意义，所以用一个归一化指标：

```
MFU（Model FLOPs Utilization）= 模型实际做的有效计算量 / 硬件峰值算力 × 时间
                             = (每条序列的 FLOPs × 序列数) / (步时 × 卡数 × 单卡峰值)
```

本项目的口径（从头到尾没变过）：

- 每条序列 **250.64 TFLOP**（Qwen3-Omni-30B-A3B，8192 token，按激活参数算，与 11/27 一致）；
- 单卡峰值 **460 TFLOP/s**（S5000 bf16）；
- **稳态**：只统计第 6–10 步的均值（前 5 步含编译、冷读、预热）；
- 8 个 rank 取最慢者再平均（木桶效应）。

所以双机 m=64 时：`512 × 250.64 / (82.1 × 16 × 460) = 21.2%`。

### 1.2 为什么口径比数字重要

- 有人报 MFU 用"理论峰值"、有人用"实测峰值"，能差 20%；
- 有人把 warmup 算进去，前几步一拖，数字就难看；
- 有人用 fp16 峰值报 bf16 的训练。

我们的纪律：**所有比较都在同一口径下、同一主机上、同时段配对**。这份教案里的每个 A/B 都遵守它。同时段两台同型号机器的 A/A 噪声约 ±0.5%，跨时段（上午 vs 凌晨）能差 2%——所以"昨晚 21.2%、今天上午 20.5%"不代表退化，只代表时段。

### 1.3 任务本身

| 项 | 值 |
| --- | --- |
| 模型 | Qwen3-Omni-30B-A3B-Instruct：多模态 MoE，48 层，128 个专家 top-8，激活约 3B 参数 |
| 数据 | 音频输入（7282 token）/ 文本输出，打包 8192 token，监督 907 token；基准 fixture 是 192 行合成样本（只用来测吞吐） |
| 训练 | 全参 SFT（含音频塔），bf16，AdamW（动量 bf16），ms-swift + Megatron Core |
| 规模 | 单机 8×S5000 80 GiB；后来扩到双机 16 卡 |

**练习 1**：用上面公式算一下 m=32（256 条/步）、步时 42.06 s 的 MFU。（答案：20.7%）

---

## 第 2 课 硬件与软件栈：你踩在这上面的东西

**学习目标**：知道每一层叫什么、哪一层出问题时该找谁。

```
你的训练脚本
  └─ ms-swift 4.5.3（Megatron 后端，负责数据模板、训练循环）
       └─ Megatron Core 0.19.1（并行策略、流水线调度、分布式优化器）+ mcore-bridge 1.6.3（把 HF 模型接进来）
            └─ TransformerEngine 2.13.0（GroupedLinear、permute、fused RMSNorm）
                 └─ PyTorch 2.9.0.post1 + torch_musa 2.9.0.post1
                      └─ MCCL 2.11.4（集合通信）+ MUSA SDK 4.3.10
                           └─ 驱动 3.3.8 → S5000 GPU（80 GiG）
宿主机：Ubuntu 22.04，内核 5.15，docker 24.0.9，runc 1.1.12，容器镜像 training-suite:v2.2.2
```

几个后面反复出现的硬件事实：

| 事实 | 数字 | 对优化的影响 |
| --- | --- | --- |
| 显存 | 80 GiB/卡 | 单机放不下不重算的激活，是整场战役的起点 |
| 单卡峰值 | 460 TFLOP/s bf16 | MFU 分母 |
| 节点内互联 | P2P/IPC over PCIe，约 24 GB/s（两卡跨 PCI switch 时经 CPU） | All-Gather 接近上限，不是瓶颈 |
| 节点间 | bond0 2×25 Gb（实测 8 流 TCP 聚合 2.5–3.1 GB/s）；400 GbE 口 4.3–4.9 GB/s；RoCE 网段不互通且 MCCL 用不了 | 决定了跨节点只能走 TCP |
| CPU | 2×EPYC 9T34，256 逻辑核；内核 5.15 | seccomp/SSB 问题的温床（第 18 课） |

**新手坑**：GPU 型号一样不代表环境一样。我们在两台机上发现 docker 的 nofile 软限制一台是 1024、一台是 1048576；内核版本决定 seccomp 行为。**换机器先核对内核、驱动、docker、runc、镜像 id。**

---

## 第 3 课 并行策略速成：DP / EP / PP / TP、ZeRO、重算

**学习目标**：能看懂"PP2×EP4×DP2"这种写法，知道每种并行在省什么、花什么。

| 策略 | 做什么 | 代价 | 在本项目里 |
| --- | --- | --- | --- |
| 数据并行 DP | 每卡一份完整模型，各算各的数据，梯度 All-Reduce | 显存 × 1（每卡一份） | DP 维度被用来切 EP |
| 专家并行 EP | MoE 的专家分到不同卡，token 按路由 All-Gather/All-to-All 发过去 | 每层两次集合通信（dispatch AG + combine RS） | EP4：每卡 32 个专家 |
| 张量并行 TP | 把每个权重矩阵切开 | 每层两次 All-Reduce | 没用（TP=1） |
| 流水线并行 PP | 按层切到不同节点，micro-batch 像流水线一样流过 | 气泡 (p−1)/m；节点间传激活 | 双机 PP=2：18 层 / 30 层 |
| ZeRO-3（分布式优化器） | 参数、梯度、优化器状态都按 DP 分片，用时 All-Gather 回来 | 每步参数 AG + 梯度 RS | expert-DP=2 时每步 9 GB AG + 9 GB RS |
| 激活重算 | 反向时不存前向激活，重新算一遍 | 多一遍前向（本项目约 +29% 步时） | 单机必须开；双机目标是去掉 |
| 1F1B 调度 | 流水线的"做 1 个前向、做 1 个反向"交错 | 首段要同时持有 p 个 micro-batch 的激活 | 首段显存是双机的核心矛盾 |

关键直觉：**MoE 层的通信量由 top-k 和 EP 决定**。EP4、top-8 时，每层每卡要 All-Gather 4 × 32 MiB = 128 MiB 的 hidden，再 ReduceScatter 回去。这就是"token 通信"——后面你会看到它占每层 44 ms 里的 9–12 ms，而且在这套栈上**藏不进计算里**。

**练习 2**：PP=2、每卡 micro-batch m=32 时，流水线气泡占步时的比例是多少？m=64 呢？（答案：(p−1)/m：3.1% → 1.6%）

---

# 第二部分 方法课

## 第 4 课 先复现，再优化

**学习目标**：理解为什么第一件事是复现而不是改代码，以及复现通过的标准是什么。

### 看到了什么

拿到 11/27 的脚本和结果（基线 4.195 s / 12.99%，最快候选 3.626 s / 15.04%），我们在 4 台新机器上重跑：

| 试验 | 主机 | 稳态步时 | MFU | 峰值显存 GiB |
| --- | --- | ---: | ---: | ---: |
| 基线 a1 / a2 | 32016 / 32017 | 4.199 / 4.201 s | 12.98 / 12.97% | 70.05 / 70.05 |
| 候选 c2 / c1 | 32016 / 32017 | 3.637 / 3.629 s | 14.98 / 15.01% | 70.22 / 70.22 |

与 11/27 偏差 ≤ 0.3%，两台机器一致 → **环境可信，基线可信**。

### 怎么想的

不复现就优化，等于在沙子上盖楼：你改了一个东西快了 5%，可能只是机器不同、时段不同。复现的同时还要建立三样东西：

1. **配对比较工具**：`compare_trials.py`——断言两个试验在同一主机、算步时差、过数值门（loss rtol 0.2%、grad_norm rtol 0.5%）；
2. **留档规范**：每个试验一个目录 `trials/<name>/`，含完整现场（脚本、日志、metrics、`source.sha256`、`trial.env`），事后能一字不差地重现；
3. **隔离的启动器**：每个试验在独立的容器里跑，互不污染。

### 怎么做的（启动器的骨架）

```bash
# launch_remote.sh：stage 一个试验 → docker run → 记录退出码
dir=trials/$TRIAL; test ! -e "$dir"            # 同名拒绝启动
cp -a trials/base/scripts "$dir/project/"      # 基底脚本
# ... 按变体 sed 修改 run_train_megatron.sh / sft_main.py ...
find "$dir/project" -type f | sort | xargs sha256sum > "$dir/source.sha256"   # 锁定现场
setsid nohup env ... bash start_sft_node.sh qwen $TRIAL 0 0,1,...,7 $image 127.0.0.1 $PORT &
```

踩过的坑：SSH 会话刚关闭时启动器被杀两次（`node0.log` 零字节）——改成 `setsid nohup … &` 并 `sleep 3`；`pkill -f` 会匹配到自己的命令行和 torchrun 启动器（两次事故），以后模式写成 `sft_mai[n]`。

**练习 3**：设计一个最小留档格式，使得三个月后别人能判断"这个数字是在哪台机、哪个镜像、哪版脚本上跑出来的"。

---

## 第 5 课 怎么看时间去了哪：trace 与归因

**学习目标**：会用 torch.profiler 的 trace 回答"每层 44 ms 花在哪"。

### 工具链（都在 `optimization_evidence/` 和 `source/`）

| 工具 | 回答的问题 |
| --- | --- |
| `trace_pp_summary.py` | GPU 忙碌率、top kernel |
| `trace_kernel_hist.py` | 按时间切片看前向/反向/optimizer 各多久 |
| `trace_cpu_op_owner.py` | 每个 GPU kernel 归到发起它的最内层 CPU 算子（kernel → correlation → External id → cpu_op） |
| `trace_idle_gaps.py` | GPU 空转按间隙大小分桶，并归到"哪个 kernel 之后、哪个之前" |
| `trace_cycle.py` | 流水线一个周期的结构（忙/闲/最大间隙） |
| `trace_coll_dist.py` | 集合通信耗时的分布（中位数 vs 尾部） |
| `pp_stage_wait.py` | 从 debug 日志算两段流水线各等对方多久 |

### 看到了什么（双机末段，每层每 micro-batch 44 ms）

| 项 | ms | 说明 |
| --- | ---: | --- |
| 专家 GEMM（TE GroupedLinear） | 8.5 | 前向 64 次 + 反向 128 次**逐专家**发射，FLOP 效率 ~50% |
| FlashAttention | 7.5 | bwd 约 48% 峰值 |
| token All-Gather / ReduceScatter | 9–12 | 字节量的下限；bf16 RS kernel 只有 47 GB/s（fp32 版 147） |
| 发射地板 | ~10 | 每层 `tokens_per_expert` 回传 CPU 的 D2H 同步 + ~280 次 kernel 发射 |
| permute / norm / 残差 / copy | ~9 | 几百个 µs 级小 kernel |

### 怎么想的：三个教训

1. **均值会骗人**。集合通信按均值算"每层 18 ms"，按中位数只有 9 ms——差的 9 ms 是流水线填充时的尾部。先看分布再下结论。
2. **归因要到 CPU 算子**。只看 kernel 名字，你不知道那 44 次 `aten::_copy_from` 是谁发的；用 correlation id 回溯到 cpu_op，才知道是分发的 `routing_map.to()`。
3. **GPU 忙碌率是第一指标**。双机两段 GPU 忙只有 ~70%，这就把问题从"kernel 太慢"改写成"有 30% 时间 GPU 在等"——等谁？用 `trace_idle_gaps.py` 看：85% 的空转是 7–10 个 ~180 ms 的大间隙（等对端数据），其余是几百个 0.1–1 ms 的发射间隙。

**练习 4**：给你一个 trace，怎样在一小时内回答"如果通信完全免费，步时能降多少"？

---

## 第 6 课 假设 → 探针 → A/B → 判定：优化的基本循环

**学习目标**：掌握这套循环，并知道"否决"也是产出。

### 循环

```
现象（trace/日志里的数字）
  → 假设（能解释现象、能预估收益、能说出怎么推翻它）
  → 探针（几十行脚本、2–4 张卡、几分钟，隔离验证机制）
  → 实现（补丁，最小侵入；单元验证逐位一致）
  → A/B（同主机、同时段、10 步、配对工具）
  → 判定（采纳 / 否决 / 中性），写进记录，否决也要写根因
```

### 两个完整例子

**例 1：分桶预取（否决，但探针值钱）**

- 现象：候选 trace 里 expert 参数 All-Gather 一次 0.265 s 全暴露。
- 假设：Megatron 在 `overlap_grad_reduce=False` 时把 bucket_size 设成 None（一整块）；拆成按层预取就能藏进计算。
- 实现：`qwen_ddp_buckets.py`，构造期临时翻 True、构造完翻回。
- A/B：160M 桶 −0.63%，40M 桶 −3.19%。**否决**。
- 根因探针（`probe_mccl_overlap.py`）：160 MB All-Gather 6.7 ms + 45 ms persistent GEMM，串行 52.5 ms；放到独立侧流 52.4 ms——**仍完全串行**。GEMM kernel 带 `persis` 占满全部 SM，MCCL 的 shader kernel 插不进去。
- 推论：这套栈上任何"框架级 overlap 开关"都不可能隐藏通信；11/27 的"overlap 省 0.27 s"其实来自避免重复 AG。
- 出路探针（`probe_ace_overlap.py`）：同一交换走**拷贝引擎**，47.9 ms（62% 被隐藏）→ 下一课的 ACE。

**例 2：手动 GC（中性）**

- 现象：~130 ms 落在 273 个 0.3–2 ms 的间隙。
- 假设：Python GC 步中停顿。
- A/B：四台机 +0.90 / +1.05 / −0.63 / −0.20%。**净零**，GC 不是来源。

### 判定的语言

- 采纳：两台以上同主机配对同向，且超过 A/A 噪声（0.3–0.5%）；
- 中性：差异在噪声内，可保留为可选项但不计收益；
- 否决：负收益或机制不成立，**必须写根因**，否则三个月后有人会再试一遍；
- "上限"这个词要慎用：只能说"当前实测最好"。第 17 课会讲我们怎么被这个词坑了一次。

**练习 5**：把例 1 写成一张卡片：现象 / 假设 / 推翻条件 / 探针结果 / 结论 / 下一步。

---

# 第三部分 单机战役：13.0% → 15.7%

> 这一部分的每一课都对应 `优化实验记录.md` 12/01 的一个小节。先看全局：单机的步时 3.46 s 里，GPU 真正在做"有效计算"的只有约一半，其余是重算、通信、发射间隙。

## 第 7 课 基线分解与显存墙

**学习目标**：学会把一步训练拆成可归因的几段，并用一张"显存账"解释为什么单机必须全重算。

### 7.1 先量：一步 4.2 s 花在哪

用 `trace_kernel_hist.py` 把 step 4 按时间切开（候选配置）：

| 段 | 耗时 | 说明 |
| --- | ---: | --- |
| 前向 | 0–1.07 s | |
| 反向阶段 | 1.07–3.08 s = **2.0 s** | = 重算一遍前向（~1.0 s）+ 真正的反向（~1.0 s） |
| optimizer | 0.4 s | |

**全重算本身约 1.0 s = 步时的 29%**，远大于此前按通信估的 0.5 s——它把 All-Gather/ReduceScatter、permute、专家 GEMM、attention 全部重跑了一遍。这是单机最大的一块。

### 7.2 再问：为什么必须重算——显存账

与 swift 日志 `memory(GiB) 62.24` 严丝合缝的一张表（EP4、expert-DP2、bf16 参数与梯度、fp32 master、bf16 Adam 动量）：

| 块 | 每卡 | 说明 |
| --- | ---: | --- |
| 专家参数 bf16（32 个本地专家，全量 gathered 缓冲） | 14.5 GB | ZeRO-3 分桶预取需要全量缓冲 |
| 专家梯度 bf16（全量缓冲） | 14.5 GB | Megatron DDP 设计 |
| 专家 master fp32（DP2 分片） | 14.5 GB | 精度必需 |
| 专家 Adam m/v bf16（DP2 分片） | 14.5 GB | 已是 bf16 |
| 稠密部分 + 音频塔 | ~9 GB | |
| **常驻合计** | **~62.4 GiB** | 第 1 步后 allocated 62.24 GiB |
| 反向阶段峰值 | 70.26 GiB | **留给激活 + 瞬时只有 ~7.9 GiB** |
| optimizer 瞬时 | 72.35 GiB | Adam 的 fp32 暂存 |
| 非 torch 开销 | ~2.4 GB | MCCL/ACE 窗口/驱动；设备峰值 80.3–81.9 GB |

不重算需要约 **29 GiB** 激活（每层约 620 MiB × 48）。能腾出大块又不动精度的手段一个都没有：bf16 master 省 7.7 GB 但更新被 ULP 吞掉；CPU offload 30 GB 走 PCIe 约 1.25 s/步；换优化器改配方；EP8 省 14.5 GB 但 token 通信翻倍。**结论：80 GB 卡 + AdamW + 精度感知优化器下，29% 的重算是硬墙。**

### 7.3 剩下的结构成本

| 项 | 耗时/步 | 能不能动 |
| --- | ---: | --- |
| EP4 token AG/RS | 0.55 s | 无预取距离（MoE 输入依赖注意力输出），藏不掉 |
| kernel 启动地板 | ~0.4 s | 两万多个 kernel；每层 283 次 GEMM 发射（TE GroupedLinear 反向逐专家循环） |
| GEMM 效率 | 43% | kernel 层 |
| expert-DP 参数 AG + 梯度 RS | 0.53 s | **这一块有戏**——见第 8、9 课 |

**练习 6**：如果显存是 96 GB，按这张账算一下不重算是否放得下、MFU 大概多少。（答案：激活 29 GiB 放得下，去掉 1.0 s 重算 → 约 2.46 s ≈ 22%）

---

## 第 8 课 通信为什么藏不进计算里

**学习目标**：理解"shader 通信 vs 拷贝引擎通信"的区别，以及怎样用一个小探针证明一个机制。

### 看到了什么

分桶预取（第 6 课例 1）没效果。trace 里 MCCL 并集 1.20 s、暴露 1.17 s，只有 0.03 s 与计算重叠。

### 怎么想的

两种可能：(a) 桶的粒度/派发时机不对；(b) 通信根本不能和计算并发。先用探针把机制钉死，再谈实现——不然会在错误的路上改一周代码。

### 探针（`probe_mccl_overlap.py`，两卡）

```python
# 三种时序：async 派发→计算→wait；计算先入队再派发；AG 放独立侧流
# 160 MB All-Gather 6.7 ms；45 ms 的 persistent GEMM 循环
async 派发 → 计算 → wait   : 52.5 ms   ≈ 6.7 + 45，完全串行
计算先入队 → 派发          : 52.7 ms
AG 放独立侧流              : 52.4 ms   仍串行（两种 TORCH_MCCL_AVOID_RECORD_STREAMS 取值一致）
```

原因：GEMM kernel 名带 `persis`——persistent kernel 占满全部 SM 直到结束，MCCL 用 SM 发数据的 kernel 插不进去。这是硬件/驱动层面的性质，**不是框架开关能改的**。

### 出路

MCCL 还有一条不用 SM 的路径：拷贝引擎（ACE，`mcclAceCommInitRank` + 对称窗口）。同一交换改走 ACE（`probe_ace_overlap.py`）："派发 → 计算 → wait" **47.9 ms**，约 62% 被隐藏；而且"计算先入队再派发"不重叠——所以必须保持 Megatron 的**预取式派发**（等本桶时派发下一桶）。

### 一般化的教训

- 并发能力要**按引擎**问：SM kernel 之间、SM 与拷贝引擎之间、拷贝引擎与拷贝引擎之间，答案不同；
- 传输快不快要看"algbw"：节点内 32 MiB AG 1.31 ms ≈ 102 GB/s，已接近 PCIe P2P 上限——**传输本身不是瓶颈，暴露才是**；
- 小集合通信的成本在排队不在调用：把 map+probs 两次 AG 合并成一次，探针实测 1.610 → 1.708 ms（更慢）。

**练习 7**：设计一个探针判断"ReduceScatter 能否与 GEMM 并发"，并写出三种可能结果各自的推论。

---

## 第 9 课 拷贝引擎同步（ACE）：实现与踩坑

**学习目标**：看懂一个生产级补丁是怎么一步步从"探针可行"做到"四台机一致 +4.8%"的。

### 假设

expert-DP 组（2 rank）的参数 All-Gather（0.265 s）和梯度 ReduceScatter（0.27 s）是两块 7.25 GB、counts 固定的交换——正是 ACE 的理想负载；按桶（160M 元素 ≈ 一层）预取提供重叠窗口。

### 实现（`qwen_ace_sync.py` + `ace_alltoall.py`）

```python
# 替换 _ParamAndGradBucketGroup.start_param_sync（只对 2-rank 组）：
#   1) 本地分片拷进对称窗口 send_win
#   2) mcclAllToAllv 在 ACE 流上交换（窗口必须是 mcclMemAlloc 分配的对称显存）
#   3) 从 recv_win 拷回 bucket.param_data
# 返回句柄的 wait() 只是让当前流等事件；Megatron "等本桶时派发下一桶" 的语义不变
class _PairSync:
    def __init__(self, group, nbytes):
        self.comm = ace_comm(group).comm             # 按 rank 集合缓存，uid 走 TCPStore 交换
        self.send_win = _alloc_window(lib, self.comm, nbytes)
        self.recv_win = _alloc_window(lib, self.comm, nbytes)
```

**踩坑（每个都保留现场）**：

| 坑 | 现象 | 修法 |
| --- | --- | --- |
| 窗口按首个桶组定尺 | 113 MB 窗口遇 160M 桶组崩溃 | 按需增长 `ensure` |
| 每桶 `empty_like` 对端缓冲到 backward 末尾才相加 | 46 × 160 MB 把显存顶到 81 GB，第 2 步停滞 | 单块暂存区，交换完立刻在 ACE 流上相加 |
| `mcclAllToAllv` 的 counts/sdispls | 算错 | 单位是**元素数**不是字节；sdispls 必须是 nranks² 全表 |
| v1 每桶组 320 MB 拷入 + 320 MB 拷出 | D2D 拷贝占 SM，0.265 s 只收回 1/4 | v2：只给对端发、只拷回对端那一半（字节减半） |
| 通信器按进程组对象 id 缓存 | 双机 PP 下 28 个组对象 → 36 GB 窗口 OOM | 按 **rank 集合** 键控（第 17 课） |

**单元验证**：`test_ace_sync.py`（2 rank、两种桶尺寸）两条路径与 `torch.distributed` **逐位一致**——先证明对，再证明快。

### 结果

| 试验 | 配置 | 稳态步时 | MFU | 同主机对照 |
| --- | --- | ---: | ---: | --- |
| aceparam_r1 | 参数 AG 走 ACE（v1） | 3.570 s | 15.26% | +1.88% |
| aceparamgrad_r1/r2 | 参数 AG + 梯度 RS（v1） | 3.491 / 3.501 s | 15.61 / 15.57% | +3.9% |
| **aceparamgrad2_r1/r3/r4** | v2（字节减半） | **3.469 / 3.465 / 3.461 s** | **15.71 / 15.73 / 15.74%** | **+4.7 ~ +5.3%** |
| b320 两台 | 320M 桶 | 3.453 / 3.469 s | 15.78 / 15.71% | 噪声内 |

四台机读数 3.461–3.491 一致。trace 里 expert-DP 参数 AG 0.265 → 0.005 s、梯度 RS 0.270 → 0.022 s；暴露的集合通信 1.17 → 0.58 s。

### 顺手做的否决（都留了探针）

- **MCCL 算法/协议/通道**（`probe_mccl4.py`）：LL128 "快 8 倍"但是**假的**——各 rank 用自己的种子生成数据后，All-Gather 8 次重复没有一次逐位正确，且 4 MiB 和 32 MiB 耗时都是 0.165 ms（根本没搬数据）。Tree 失败；LL 慢 14×；通道/缓冲无差。**默认 Ring/Simple 是这套 MUSA MCCL 唯一正确的快路径。**
- **梯度 hook `copy_` 代 `add_`**：四台 +0.05 ~ +0.68%，噪声内。
- **TE 原生 fused permute**：读源码发现每层 dispatch 的主机同步（`local_map.sum(0).cpu()`）与 fused 无关，还要修 ABI，收益 ~0.05 s → 降级。
- **GEMM 发射结构**：每层每步 283 次 GEMM 发射，`ssgemm_tn_*` 各 1518 次 = 32 个本地专家——TE 反向逐专家循环在 C++ 里，Python 改不了 → 移交 kernel 侧。

### 停滞事件与一条血的教训

15 次运行里 2 次在某步停滞 3–4 分钟（8 卡持显存、无报错、日志不动）。取到一个 rank 的主线程栈停在 `qwen_permute_reuse.py:11`（路由计数回传处等 GPU）——CPU 在等一个没算完的 GPU 结果，真正卡住在更上游，未定位。**操作失误**：用 `pkill -USR1 -f sft_main.py` 取栈，把命令行里含同样字串的 torchrun 启动器一起打了（退出码 138）；逐 rank 发 SIGUSR1 又与 `mthreads-gmi` 采样线程撞上段错误。**这套栈上不能用 SIGUSR1/faulthandler 取栈**；停滞只记录（日志 mtime、GPU 状态），要栈得用 py-spy/gdb 类外部工具。

**练习 8**：为什么"单元验证逐位一致"要在性能 A/B 之前做？如果先做 A/B 会怎样？

---

## 第 10 课 单机剩下了什么

到 aceparamgrad2 为止，单机采纳了：融合 permute 复用（11/27 候选，+1.5%）、ACE 同步（+4.8%）、bf16 Adam 动量与 bf16 combine（11/27 夜）。否决了：分桶预取、MCCL 协议、GC、dispatch 合并、grad copy、TE fused permute。

**上限账**：剩余可争取的只有 ACE 派发批量化（~0.03–0.05 s）和去掉 dispatch 的 `.cpu()` 同步（~0.1 s）；拿不到的是 token 通信 0.55 s、重算重复的 dispatch 0.27 s、启动地板、GEMM 效率。**同配置上限约 3.2–3.3 s ≈ 17%；20% 要么换卡（≥96 GB 去掉重算 → ~22%），要么动 kernel。**

这一课的结论直接决定了下一步：**既然单机的墙是显存，那就把模型切到两台机上**——第四部分。

---


# 第四部分 多机战役：15.7% → 21.2%

## 第 12 课 为什么要跨节点，三条路线怎么选

**学习目标**：学会在动手前把可行路线列出来、逐条用数字否决。

### 问题重述

单机的墙是显存：常驻 62.4 GiB，留给激活只有 7.9 GiB，不重算要 29 GiB。用户给的条件：没有 96 GB 卡，有 4 台 80 GB 的机器，"都用起来"。

### 三条路线

| 路线 | 做法 | 每步跨节点流量 | 判定 |
| --- | --- | --- | --- |
| 2 机 EP8 + 跨节点 expert-DP | 专家切到两台机，参数/梯度跨机同步 | ~35 GB/步梯度 | **否决**：流量太大 |
| ACE 走跨节点 | 拷贝引擎 + 对称窗口过 RoCE | — | **不可用**：`mcclCommWindowRegister rc=1`，对称窗口在 NET/IB 下不支持 |
| **流水线并行 PP** | 按层切到不同节点，节点间只传激活 | 每 micro-batch 每卡 32 MiB（[8192, 1, 2048] bf16） | **采用**：expert-DP 留在节点内，无跨节点专家交换，重算可以去掉；代价是气泡 (p−1)/m |

选 PP 的关键直觉：**让跨节点只传"最薄"的东西**。激活 32 MiB 远小于梯度的 GB 级；用多 micro-batch 把气泡摊薄（m=32 时 3.1%，m=64 时 1.6%）。

**练习 9**：如果换成 PP=4，气泡在 m=8 / 16 / 64 时各是多少？为什么 4 机最后反而更低效（第 16 课揭晓）？

---

## 第 13 课 跨节点通信的三个坑

**学习目标**：看到一个"慢"的现象，怎样一路追到硬件/驱动的根因。

### 坑 1：第一版 4 机流水线 59 s/步

Socket 版 p2p 慢到离谱。追查顺序：MCCL 日志 → 探针复现 → 换传输 → 换内存类型。

### 坑 2：RoCE 在 8 rank/节点下必崩

`stack smashing detected`，换 HCA（`mlx5_bond_0` → operation aborted）、关 GDR 都一样；而 2 节点 × 1 rank 的 RoCE 探针正常（RTT 2.3 ms）。结论：**MCCL 2.11.4 的 IB 传输初始化在多 rank 共享 HCA 时越界**。复现探针 `probe_mccl32.py`，1 分钟。这条直接判了 4 机 20% 的死刑（第 16 课）。

### 坑 3：Socket 大消息病态慢 → 根因是 pinned 内存

- 32 MiB 点对点往返中位 **1.8–3.9 s**（≈ 11 MB/s），标量却正常；
- gloo 120–145 MB/s；我自己写的 TCP 中转（用 pinned 缓冲）也慢；
- 裸 TCP 在 bond0 有 2.6 GB/s、400 GbE 口 4 GB/s——**网络没问题，是内存**；
- 探针 `probe_pinned_send.py`：**CPU 读 MUSA pinned 主机内存只有 6–124 MiB/s，普通（pageable）内存 1775 MiB/s**。

所有从 pinned 内存发送的用户态传输（gloo、MCCL Socket、我的第一版 TCP）都栽在这上面。修法：**用 pageable 内存中转**，TCP 32 MiB ≈ 25 ms；m=2 的步时从 9.4 s 降到 3.29 s。

### 方法论

三个坑都是用**隔离探针**钉死的：几十行脚本、2–4 张卡、几分钟、一次只变一个变量。没有探针，你只能猜"是网络慢还是 MCCL 慢"。

**练习 10**：写一个探针，区分"网络带宽不够"和"发送端内存读取慢"。

---

## 第 14 课 TCP 流水线：设计、实现与加固

**学习目标**：看懂一个替代 MCCL p2p 的用户态传输是怎么设计和演进的。

### 设计约束

- Megatron 的流水线只调用 `isend/irecv`（`_batched_p2p_ops`）——只要替换这两个函数，调度器不用动；
- 跨节点带宽 2–3 GB/s，32 MiB 约 15–25 ms，不在关键路径上（第 17 课用 400 GbE 实测确认）；
- 只传激活和反向的梯度，形状固定 [8192, 1, 2048] bf16。

### 实现（`qwen_tcp_p2p.py` + `qwen_gloo_p2p.py`）

```
v1（pageable 中转）   tcp_isend: tensor → pageable host → sendall        9.4 → 3.29 s/步（m=2）
v2（帧头流式）        <Q 长度帧头> + 接收线程预读进 4 槽环 + 后台发送线程 + 控制面独立 socket
v3（异步暂存）        发送线程自己做 D2H；读线程收到直接 H2D 落 GPU 环；主线程只剩 D2D（m=64 −1~3%）
加固                  每 peer 独立监听口；建连超时换端口重建（≤3 次）；accept 循环永不退出；抬高 RLIMIT_NOFILE
```

与 Megatron 的接入有三个细节，每个都踩过：

1. **swift 会把 `_batched_p2p_ops` 换成 group=None 的包装**——我们的补丁必须在 swift 之后再装回（模块全局在调用时查）；
2. Megatron 期望返回 **list**（`reqs=[]`），回写收到的张量要放在 `no_grad` 下；
3. 流水线链上的标量 all_reduce/broadcast（梯度范数、embedding 同步）走控制 socket 上的链式归约；全局组的标量留给 MCCL。

另有 `qwen_skip_rank1.py`：expert-DP=1 时跳过 Megatron 的 16+8 次 1.5 GB"单卡 All-Gather/ReduceScatter"自拷贝。

### 建连竞态：一个没找到根因但被工程化解决的问题

r40–r42 三次都在 TCP 网格建连处超时（每次 1–2 个 rank 对，如 6↔14），全是 node 0 侧 accept 没返回、对端 connect 已成功；独立探针 `probe_mesh.py` 同代码路径 3/3 通过——只在训练上下文（MCCL 数百条 Socket 连接之后）出现。没找到根因，做了三层加固后不再影响实验。**这是工程上可接受的结局：先让问题不致命，再留线索。**

**练习 11**：为什么 v2 的"预读环形缓冲"在 m=8 时把首段接收等待从 ~190 ms 降到 3 ms，但步时没变？（提示：末段等的是首段的计算，不是传输）

---

## 第 15 课 显存账、切层与重算窗口化

**学习目标**：学会用一张显存账解释每一次 OOM，并用它指导切分。

### 先修正账本

此前按"每 rank 行数"估激活，**估小了 4 倍**。用 trace 和峰值反推：每层每 micro-batch 激活 **EP8 下 1.5 GiB、EP4 下 0.87 GiB**（gathered hidden 128/256 MiB、X_p 64/256、fc1 out、act、fc2 out、unpermuted、QKV、残差…）。1F1B 的在飞数：**首段 = p，末段 = 1**。

| 配置 | 结果 | 账 |
| --- | --- | --- |
| PP2 EP8 24/24 选择性重算 | 第 4 步 OOM 74.6 GiB | 2 个在飞 × 24 × 1.5 |
| PP2 EP4 20/28 不重算 | 第 2 步 OOM 75.3 GiB | 2 × 20 × 1.1（首段实测每层 1.1） |
| PP2 EP4 + 全量 moe 重算 | 26.3 s，16.6% | 放下了，但重算 0.5 s/段/micro-batch |
| **PP2 EP4 22/26 + 窗口化重算** | **25.3 s，17.3%**，峰值 58.2 GiB | 首段 2 个在飞只重算 1 个 |

### 窗口化重算（Pipedream 窗口规则）

只需要在"在飞最久"的 micro-batch 上省显存。Megatron 的 `moe_layer.recompute_moe` 是每次前向读取的实例属性，补丁按 micro-batch 翻转：`k % (pp − 段序) < N` 的重算，末段（在飞 1 个）永不重算。`--num_microbatches_with_partial_activation_checkpoints` 不能用——它的语义是"其余 micro-batch 做**全**重算"，且 swift 不接这个参数。

**一个自己埋的 bug**：补丁只在 `window > 1` 时翻转，末段一直保持初始化的 True → r11/r12 的末段其实每个 micro-batch 都在全量重算。修复后 20/28 → 24.0 s / 18.1%。

### 两段都不重算：18/30

每层不重算的 fwd+bwd 实测 **44 ms**。首段 18 层 + 音频塔 + embedding，2 个在飞 × 18 × 1.1 ≈ 44 GiB 激活 + 25 GiB 常驻 = 68.7 GiB 峰值，刚好放下；末段 30 层 1 个在飞。

| 试验 | 配置 | 步时 | MFU |
| --- | --- | ---: | ---: |
| r22/r23 | 18/30 两段不重算，m=32 | 43.6 / 44.0 s | **19.9 / 19.8%** |
| r26/r27 | m=64（400 GbE / bond0） | 85.6 / 86.0 s | **20.4 / 20.3%** |

**练习 12**：为什么首段是 18 层而不是 16 或 20？（答：20 层 → 2 × 20 × 1.1 = 44 + 更多 → 75 GiB OOM；16 层能放下但末段要 32 层，末段 32 × 44 ms = 1.41 s/micro-batch 比首段更慢，整体更慢。）

---

## 第 16 课 4 机为什么放弃

| 事实 | 数字 |
| --- | --- |
| PP4×EP4×DP2 窗口化 m=64 实测 | 68.0 s/步，**12.8%** |
| 每段每 micro-batch | 1.02 s，而计算只有 0.53 s |
| 多出来的 | **3 个段边界的 TCP 传输**：8 rank × 32 MiB 挤 bond0 2 GB/s ≈ 128 ms/跳，串行在关键路径上 |
| RoCE 本可解（2.3 ms/跳，含跨网段） | 但 MCCL IB 初始化在单节点多进程时必崩（第 13 课） |
| 33.6 的 400 GbE（172.31.x）与其余三台（172.21.x）无三层路由 | 只能走 bond0 |

要到 4 机 20%：修 MCCL 多进程 IB 初始化，或打通 33.6 的三层路由（每跳 128 → 64 ms，推算也只有 ~17%），或激活压缩（数值变更需拍板）。用户随后决定只保留两台机，4 机路线关闭。

**教训**：机器多不等于更快。每多一个段边界就多一次暴露的传输；先算"边界代价 × 段数"再决定用几台。

---

## 第 17 课 追 22%：试死的路与被纠正的"上限"

**学习目标**：学会识别自己什么时候把"当前最好"说成了"上限"，以及一个外部批评怎样把假设重新打开。

### 一个被批评推翻的判断

12/02 中午我们写下"双机实测上限 20.4%，框架层已无杠杆"。Claude（外部模型）的批评指出了几个站不住的地方：18/30 的切分没有证明最优（末段 30 层 × 43.75 ms = 1.31 s，首段只有 ~0.87 s，首段 1/3 时间在等）；ACE 没有被正确否决；A2A 的字节量结论前后矛盾；"kernel 时间账"各项相加超过总长。

我们把每一条都重新量了一遍：

| 被批评的点 | 重新实测 | 结果 |
| --- | --- | --- |
| 18/30 不是最优？ | 21/27 + 首段窗口化重算（r48） | **47.0 s，比 18/30 慢 7%**：首段 MoE 重算真实代价 22 ms/层（每个被重算的层 ~40 ms，接近再跑一遍前向+反向） |
| 首段能不能多放一层？ | 19/29 不重算（r52）、首段保留 core-attn 重算（r54） | 步时逐 步变慢后 OOM；core-attn 重算不省显存 → **首段 18 层是 80 GB 的硬顶** |
| 优化器状态卸载到 CPU 换显存？ | `--optimizer_cpu_offload`（r55b） | 第 2 步卡死：Megatron 把状态放 **pinned 主机内存**，而这台机 CPU 读 pinned 只有 6–124 MiB/s（第 13 课的坑又出现） |
| A2A 分发器 | fused permute 崩；非 fused 第 1 步停滞 | 不可用；且 top-8/EP4 下 A2A 字节是 AG 的 2 倍（每 token 被 8 个专家引用） |
| 全段分桶 + 预取 | r46：44.0 vs 43.2 s | 中性偏负——shader MCCL 整块还是分桶都不能与计算重叠 |
| ACE 接入双机 | 7 次启动（r13/14、r36、r38、r40–r45、r47） | 修了 6 个自己的 bug（见下），第 7 次第 2 步停滞；预期 +1–2%，停止 |
| torch.compile 末段 layer | Dynamo 字节码变换断言失败 | mcore_bridge 的 layer 这版 Dynamo 处理不了 |
| 编译音频塔 / CUDA Graph | 无收益 / 输出被覆写崩溃 | — |
| 关音频塔检查点 | 18/30 OOM；16/32 MCCL RS 失败 | 放不下 |
| m=128 | 167 s → 20.85% | 比 m=64 慢 2%，m=64 是甜点 |
| 400 GbE 路径 | 步时持平 | 传输不在关键路径 |

**批评里有一条是对的，而且值 0.8 个点**：我们漏了一个明显的系统级杠杆——这就是第 18 课。

### ACE 在双机里修的 6 个 bug（一份"自己挖坑"清单）

1. `_PairSync`/`ace_comm` 按进程组对象 id 缓存 → PP 下 28 个桶组各开通信器 → 36 GB 窗口 OOM → 改按 **rank 集合**键控；
2. uid 广播依赖两边传入同一组对象 → 改走 **TCPStore** 交换；
3. 窗口按 `ddp_config.bucket_size` 定尺 → 这版 Megatron 的 bucket_size 是**字节**，多乘一次元素大小 → 640 MB 对称窗口 `mcclMemAlloc rc=1`；
4. TCP 网格建连竞态（第 14 课）；
5. 重试里放了一个非集合的 barrier → 自己挂死；
6. 最后撞上 Megatron 的"非首段不分桶"（下文）：末段首个桶组是整块 **9 GB**，ACE 要开 18 GB 窗口当然失败。

### 一个真正的发现：Megatron 在非首段流水线上关闭了参数分桶

`distributed_data_parallel.py:105`：`if disable_bucketing or pp_rank > 0: self.bucket_size = None`，注释说"这些 stage 的数据并行通信不在关键路径上"。我们的末段有 30 层、是瓶颈段，这个假设不成立——**之前所有 PP 试验里，每段的专家参数都是一整块（7.3 / 9 GB）暴露地 AG + RS，各 ~0.75 / 0.9 s/步**。修法：DDP `__init__` 期间给 `pp_group` 套一个 `rank()` 返回 0 的代理。但实测 r46 中性——因为 shader 通信不能重叠，分桶只是把大块切成小块。发现是真的，收益是零。**这样的结果也要写下来。**

---

## 第 18 课 意外收获：Docker 的 seccomp 让 CPU 慢了 3–4%

**学习目标**：一个系统级参数怎样被验证、量化，以及为什么它能推广到其它训练。

### 线索

用户在群里看到一条：`--security-opt seccomp=unconfined` 对性能影响很大。我们所有容器都没带这个参数——也就是说 70 多个试验都带着默认 seccomp 在跑。

### 机制（在宿主机上核实）

```
内核 5.15，runc 1.1.12，docker 24.0.9
宿主机：            Speculation_Store_Bypass: thread vulnerable        （SSB 缓解关）
默认 seccomp 容器： Speculation_Store_Bypass: thread force mitigated    （被强制打开！）
unconfined 容器：   thread vulnerable
```

装了 seccomp 过滤器但 runc 没设 `SECCOMP_FILTER_FLAG_SPEC_ALLOW`，内核 < 5.16 不会自动放开。SSB 缓解拖慢的是访存密集的 CPU 代码——Python 调度、kernel 发射路径（ioctl）、用户态 memcpy。我们的负载每 rank ~300 线程、每层 D2H 同步后的发射地板，正中下怀。

### 数字（同主机 A/B）

| 试验 | 配置 | 步时 | MFU |
| --- | --- | ---: | ---: |
| r32/r33 | 18/30 不重算 m=32，默认 seccomp | 43.23 / 43.70 s | 19.9% |
| **r49** | + `seccomp=unconfined` | **42.06 s** | **20.7%** |
| r26/r27 | m=64，默认 | 85.6 / 86.0 s | 20.4% |
| **r61** | m=64 + unconfined | **82.11 s** | **21.2%** |

步时 −2.7% ~ −4.1%，零成本、可叠加。**它是系统级效应，不是模型专属**：对 CPU 侧有份量的任何训练都适用；其它集群先在容器里 `grep -E "Seccomp|Speculation_Store_Bypass" /proc/self/status`，看到 `thread force mitigated` 才有收益；内核 ≥ 5.16 或 runc ≥ 1.2 默认就不开这个缓解。

**练习 13**：为什么博客里纯 CPU 负载快了 37%，我们只有 3–4%？（答：我们的关键路径主要在 GPU，CPU 侧只占发射地板那一块。）

---

## 第 19 课 正确性纪律：一个 NaN 教会我们的事

**学习目标**：性能补丁同样要过正确性门；知道"数值变更"要单列声明。

### NaN 事件

异步 TCP 暂存（r51 起默认开）在 m=8 的 trace 运行里撞出 **NaN 梯度**（rank 6/14，正好是一对 TCP 对端）。两处竞态：

1. 发送线程还在从张量拷贝时，主线程已从 `wait()` 返回，**源张量的显存可能被复用改写**；
2. 接收侧 D2D 拷贝刚入队就释放了 GPU 环槽，读线程可能提前覆写。

修法：发送前 GPU `clone()` 成私有缓冲；接收侧用事件守住槽位释放；默认改回同步，修复版验证 10 步无 NaN。之前 12 次运行没炸只是时序没撞上——**"没炸"不等于"对"**。

### 数值门与数值变更

- 数值门（loss rtol 0.2%、grad_norm rtol 0.5%）沿用 11/27，**只记录不否决**——基线 A/A 自己都超门（第 1 步 bf16 噪声）；
- 但 loss 轨迹必须对齐：0.437 → 0.011 与 11/27 基线一致；
- **数值变更单列**：bf16 router/combine（路由权重与跨 rank 专家求和在 bf16）、bf16 Adam 动量。它们是收益的一部分，必须写进交付文档的"已知边界"。

### 稳定性

10 步级：97 个试验；间歇停滞约 40 次双机运行出现 2 次（r47、r62），重起即可；**长跑未测试**，交付文档如实写明，建议加 watchdog。

**练习 14**：设计一个 5 分钟的正确性测试，能抓住"发送源张量被复用"这类竞态。（提示：故意让发送线程慢 200 ms。）

---

# 第五部分 交付课

## 第 20 课 从脚本到镜像

**学习目标**：把一堆散落的补丁和启动器变成"一个 `docker run` 就能跑"的镜像，并保证运行时栈一字不变。

### 设计

原来的流程是"宿主机启动器 stage 试验目录 → docker run 基底镜像 → 容器内跑"。镜像化后：

```
镜像 /opt/qwen-omni-mfu/{launch.sh, run_node.sh, source/, base/, deps/, docs/}
宿主机只需 run_node.sh：docker run --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1
                          --security-opt seccomp=unconfined --entrypoint bash -e <knobs> -v WORK:/repro IMAGE /opt/qwen-omni-mfu/launch.sh
launch.sh：校验挂载（模型、manifest）→ 填交付配置默认值 → exec 启动器（IN_CONTAINER=1：直接 exec 容器入口）
```

### 五次失败的 imgtest，每个都是一堂小课

| 次序 | 现象 | 根因 | 教训 |
| --- | --- | --- | --- |
| 1 | `cp: cannot stat source/xxx.py` | 多文件 cp 只改了第一个参数的前缀 | 批量替换后要 grep 残留 |
| 2 | `container_sft_pp.sh: No such file` | stage 时入口文件被改名 | 容器模式要沿用现有约定 |
| 3 | 跑的是基底镜像的 pip 安装 | 漏了 `--entrypoint bash` | `docker run IMG bash x.sh` 不等于覆盖入口 |
| 4 | `cannot execute binary file` | `--entrypoint bash` 后又写了 `bash` | 入口与参数别重复 |
| 5 | `No matching distribution found for qwen-omni-utils` | **打包漏了 deps**（qwen_omni_utils 是 swift 加载 Qwen3-Omni 必需的，实验容器靠 PYTHONPATH=/repro/deps 找到） | 打包前先 `pip list` 对比"实验现场"和"包" |

imgtest6 通过：10 步退出 0，第 6–10 步 43.6 s（m=32）。

### 京东规范镜像

- 基底换成 `registry.mthreads.com/mcconline/training-suite:v2.2.2`（四季青 `harbor.mthreads.com:4433/his-test/training-suite:v2.2.2`）——先用 registry API 核对 manifest digest，确认与实验镜像一致；
- 京东 2026-11-10 Dockerfile 配方照用，**删掉 torch4keras 那行 RUN**（它会 `pip install torch`，可能替换实测栈）；
- 构建机：实验室 GPU 机没有外网；记忆里 10.121.120.6 有外网且共用 NFS，从 32.16 用 sshpass 跳过去 build（4 分钟）；
- 验证：`verify_jd_image.sh` 对比基底与临时镜像的 `pip list`——**零删除零变更，新增 50 个全是 jupyter 系**；京东规范项（sshd 22、code-server、工具集、LD_LIBRARY_PATH、libmusa 占位清理）全过；
- 命名按京东规范：`joybuilder-test-cn-northwest-1.jcr.service.jdcloud.com/joybuilder-training/mthreads-opt-training-suite:v2.2.2-qwen3-omni-30b-a3b-v1-20261203-musa4.3.10-torch2.9.0-py3.12.13-ubuntu22.04-amd64`，已 tag 未推送（需京东账号登录）。

**如实写"未测试"**：京东配方层改了 LD_LIBRARY_PATH（去掉 `/usr/lib/x86_64-linux-gnu`）并删了 0 字节 libmusa 占位——mt-container-toolkit 注入的驱动库能否正常解析，需在 GPU 节点实跑确认；构建机无 GPU、44 GB 导出太慢，没能在当天完成回灌验证。文档里写成了"未测试"并给出推送前的验证命令。

---

## 第 21 课 文档与证据体系

**学习目标**：知道一个性能战役应该留下什么，以及怎样措辞才不会误导后来的人。

| 文档 | 作用 | 读者 |
| --- | --- | --- |
| 优化实验记录.md | 逐条：假设、改动、试验表、判定、根因、证据路径 | 三个月后的自己、接手的人 |
| 优化清单.md | 一页表：采纳 N 项 / 否决 M 项，各带收益 | 想快速了解的人 |
| MUSA训练优化报告.md | 分析、归因、剩余空间 | 评审、kernel 团队 |
| MFU优化交付报告.md | 结论、配置、用法、实现、边界、证据索引 | 交付对象 |
| GUIDE.md / IMAGE.md / 临时训练镜像说明.md | 怎么用 | 使用者、京东 |
| 每个试验目录 | 完整现场 + `source.sha256` + `trial.env` | 审计 |

**措辞纪律**：只能说"当前实测最好"，不能说"上限"——除非你证明了对每一条可能的路径都有实测否决（第 17 课）。三态标注：【实测】【推断】【开放】。

---

# 第六部分 展望

## 第 22 课 剩余 0.8 个点在哪

每层每 micro-batch 44 ms（双机末段，不重算）：

| 项 | 实测 | 问题 | 预算 |
| --- | ---: | --- | ---: |
| token AG/RS | ~12 ms | bf16 ReduceScatter kernel 47 GB/s（fp32 版 147） | 追平 fp32 → **−6 ms** |
| 专家 GEMM 逐专家发射 | 8.5 ms | 191 次/层，效率 ~50% | grouped 单次发射 → −3 ms |
| FlashAttention | 7.5 ms | bwd 48% 峰值 | 到 75% → −2.5 ms |
| 发射地板 | ~10 ms | 每层 `tokens_per_expert` D2H 同步 + 280 次发射 | 设备侧 m_splits + 融合 → −5 ms |
| 小 kernel | ~9 ms | µs 级 norm/permute/copy | 融合 → −2 ms |

全部做到：44 → ~28 ms，MFU ~32%；做到一半即过 22%。首段另有音频塔 ~3000–4000 个 µs 级 kernel（HF 实现，参数显式训练，反向不可省）。另一条：两段 GPU 忙只有 ~70%，首段 ~0.3 s/micro-batch 的内部空转未完全归因——这是一个【开放】问题。

---

## 第 23 课 带走的 12 条

1. **先复现再优化**，同时建立配对工具、留档规范、隔离启动器。
2. **口径先行**：峰值、稳态、batch、卡数写死在工具里，不让数字漂。
3. **先量后改**：trace 归因到 CPU 算子，先看分布再看均值，GPU 忙碌率是第一指标。
4. **假设要能被推翻**：每个假设配一个几分钟的探针。
5. **否决也要写根因**，否则有人会再试一遍。
6. **通信能不能重叠要按引擎问**：shader vs 拷贝引擎，答案不同。
7. **显存账要和日志严丝合缝**，估小 4 倍的教训。
8. **换机器先核对内核/驱动/docker/runc/镜像 id**——两个系统级发现都来自这里。
9. **"没炸"不等于"对"**：性能补丁也要过正确性门；数值变更单列。
10. **"上限"要慎说**；外部批评有时值 0.8 个点。
11. **机器多不等于快**：先算边界代价 × 段数。
12. **交付是把现场变成可复现的产物**：镜像、文档、证据；没验证的写"未测试"。

---

# 附录 A 术语表

| 术语 | 解释 |
| --- | --- |
| MFU | 模型有效计算 / (时间 × 卡数 × 峰值算力) |
| 稳态 | 本项目取第 6–10 步均值 |
| EP / DP / PP / TP | 专家并行 / 数据并行 / 流水线并行 / 张量并行 |
| ZeRO-3 | 参数、梯度、优化器状态全部分片，用时 All-Gather |
| 1F1B | 流水线调度：一个前向一个反向交错 |
| 重算（recompute / checkpointing） | 反向时重新算前向以省激活显存 |
| All-Gather / ReduceScatter | 集合通信：收集所有分片 / 归约后分发 |
| pinned / pageable | 锁页 / 可换页主机内存；本平台 CPU 读 pinned 极慢 |
| ACE | 拷贝引擎（Async Copy Engine），不占 SM 的数据搬运路径 |
| trace | torch.profiler 导出的时间线（Chrome JSON） |
| seccomp / SSB | Linux 系统调用过滤 / Speculative Store Bypass 缓解 |
| 数值门 | 比较两次运行 loss/grad_norm 的容差 |

# 附录 B 命令速查

```bash
# 双机（node 1 先，node 0 后）
WORK=/shared/qwen MODEL_DIR=$WORK/models/Qwen3-Omni-30B-A3B-Instruct DATA_DIR=$WORK/fixtures/qwen \
IMAGE=<镜像> MODE=pp NNODE=2 NODE_RANK=<0|1> MASTER_ADDR=<node0> PORT=29870 TRIAL=t1 bash run_node.sh
# MFU
echo "512 * 250.64 / (T * 16 * 460)"     # T = 第 6–10 步均步时
# 看两段互等（需 QWEN_GLOO_DEBUG=1）
python3 source/pp_stage_wait.py trials/<TRIAL>
# GPU 空转归因 / 周期结构
python3 source/trace_idle_gaps.py trace_rank8.json 0.3
python3 source/trace_cycle.py trace_rank8.json
# 容器里核对 seccomp/SSB
grep -E "Seccomp|Speculation_Store_Bypass" /proc/self/status
# 基底镜像 manifest 对比
docker image inspect -f '{{json .RepoDigests}}' <base>
```

# 附录 C 时间线

| 日期 | 事件 |
| --- | --- |
| 11/26–27 | 原战役：基线 13.0%，最快候选 15.0%（融合 permute、参数 overlap、bf16 combine） |
| 12/01 17:06 | 4 台新机复现通过（偏差 ≤ 0.3%） |
| 12/01 18:36 | 分桶预取否决 → 探针发现 shader MCCL 不能与 persistent GEMM 并发 → ACE 探针 62% 可隐藏 |
| 12/01 19:26 | aceparamgrad v1 +3.9%；v2（字节减半）**15.7%** |
| 12/01 20:30 | 显存账：常驻 62.4 GiB，重算是硬墙；单机上限 ~17% |
| 12/02 00:00 | 多机战役：RoCE 崩、Socket 慢 → 根因 pinned 内存 → TCP pageable 中转 |
| 12/02 04:10 | 窗口化 MoE 重算 → 17.3% |
| 12/02 日间 | 修末段全重算 bug → 18.1%；18/30 两段不重算 m=32 → **19.9%** |
| 12/02 午间 | m=64 → **20.4%**（目标 20% 达成）；4 机 12.8% 放弃 |
| 12/02 下午–晚 | A2A、绑核、ACE 接入 7 次、全段分桶、发现 Megatron 非首段不分桶 |
| 12/02 深夜 | 外部批评 → 重测配平（否决）；**seccomp/SSB → m=32 20.7%** |
| 12/03 凌晨 | m=64 + seccomp → **21.2%**；异步 TCP 的 NaN 竞态修复；归因修正（两段 GPU 忙 70%） |
| 12/03 上午 | m=128 更慢；同步/异步对照；时段噪声 ±2% |
| 12/03 下午 | 镜像化（IN_CONTAINER 模式，imgtest1–6）；京东规范镜像构建与 pip 对比；文档包 |

# 附录 D 练习答案提示

1. 256 × 250.64 / (42.06 × 16 × 460) = 20.7%。
2. (p−1)/m = 1/32 = 3.1%；1/64 = 1.6%。
3. 至少含：主机名、镜像 id、脚本 sha256、全部 env、步时、退出码。
4. 把集合通信 kernel 的时长从关键路径里扣掉、用"通信完全并发"的模型重算 GPU 忙碌区间——这正是第 8 课探针给出的事实基础。
5. 略。
6. 2.46 s ≈ 22%。
7. 略。
8. 先证明对再证明快：否则快可能是"少算了"。
9. 1/8 = 12.5%、1/16 = 6.3%、1/64 = 1.6%；4 机的问题是段边界的传输不在气泡里而在关键路径上。
10. 同一消息：发往 loopback vs 发往对端；同一对端：pinned vs pageable 缓冲。
11. 因为瓶颈段等的是对方的计算。
12. 见第 15 课。
13. 见第 18 课。
14. 略。
