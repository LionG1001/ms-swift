# Qwen3-Omni-30B-A3B 全参 SFT 在 S5000 上的 MFU 优化 — 交付报告

> 2026-12-01 ~ 12-03，机器 10.121.32.16 / 10.121.32.17（各 8×MTT S5000 80 GiB）。镜像 `registry.mthreads.com/mcconline/training-suite:v2.2.2`（四季青 `harbor.mthreads.com:4433/his-test/training-suite:v2.2.2`），MUSA 驱动 3.3.8，torch/torch-musa 2.9.0.post1，ms-swift 4.5.3 + Megatron Core 0.19.1 + mcore-bridge 1.6.3 + TE 2.13.0，MCCL 2.11.4。
> 口径：**MFU = 有效训练 FLOPs（250.64 TFLOP/序列）× 序列数 ÷（稳态步时 × 卡数 × 460 TFLOP/s）**，稳态取第 6–10 步均值；每项收益都是同主机 A/B。跨时段 A/A 噪声约 ±2%，同时段 ±0.5%。
> **关于 460 这个分母（12/06 补充）**：460 是 S5000 的**手册值**。单卡实测（`source/probe_peak_gemm.py`、`probe_peak_gemm2.py`，mublas bf16，方阵 16384³，NN/TN/NT 三种布局、fp32 累计、持续 3 s 不降频）机器**实际能跑出的 bf16 峰值是 ~410 TFLOP/s**，专家 GEMM 形状 388，批量注意力 bmm 只有 75。本报告全部 MFU 仍按**与京东约定的 460 口径**报告以便横向比较；若按实测可达峰值 410 折算，双机最好成绩为 **23.8%**、单机最好成绩为 **17.7%**。两个口径的关系是 ×460/410 = ×1.12。专家 GEMM 的 264 TFLOP/s 因此是实测峰值的 65%（不是手册口径下的 57%）。

## 1. 结论

| 规模 | 配置 | 步时 | MFU | 对起点 |
| --- | --- | ---: | ---: | ---: |
| 起点（11/27 基线，12/01 复现） | 单机 8 卡 EP4×DP2，全重算 | 4.20 s / 8 条 | 13.0% | — |
| 起点（11/27 最快候选，12/01 复现） | 单机，fused permute + 参数 AG 分桶 | 3.63 s / 8 条 | 15.0% | — |
| **单机最佳** | + ACE 拷贝引擎同步 | **3.46 s / 8 条** | **15.7%** | +21% / +4.8% |
| **双机最佳（交付配置）** | PP2×EP4×DP2，18/30 两段不重算，m=64，TCP 流水线，seccomp=unconfined | **82.1 s / 512 条** | **21.2%** | — |

目标 20%（与京东拍板）**双机已达到并超过**；单机受 80 GB 显存墙限制停在 15.7%。2 机 22% 差 0.8 pt，剩余空间在 kernel 层（§9）。

### 1.1 逐步指标（京东原需求：step 耗时 / SM active / DRAM active / MBU / MFU / 显存峰值）

双机交付配置 r61（PP2×EP4×DP2，18/30 不重算，m=64，`seccomp=unconfined`），稳态第 6–10 步：

| step | 耗时 (s) | SM active (%) | DRAM active (%) | MBU (%) | MFU (%) | 峰值显存 alloc / 设备 (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 338.08 | 27.1 | 43.6 | 0.11 | 5.2 | 62.9 / 71 |
| 2 | 81.92 | 83.8 | 90.0 | 0.38 | 21.3 | 71.4 / 79 |
| 3 | 79.81 | 85.8 | 91.0 | 0.39 | 21.8 | 71.3 / 79 |
| 4 | 82.58 | 83.2 | 91.1 | 0.37 | 21.1 | 71.3 / 79 |
| 5 | 82.73 | 83.9 | 91.0 | 0.37 | 21.1 | 71.2 / 79 |
| 6 | 81.66 | 84.3 | 91.0 | 0.38 | 21.4 | 71.2 / 79 |
| 7 | 82.32 | 83.7 | 91.1 | 0.38 | 21.2 | 71.1 / 79 |
| 8 | 82.28 | 84.9 | 91.1 | 0.38 | 21.2 | 71.1 / 79 |
| 9 | 82.01 | 84.8 | 91.1 | 0.38 | 21.3 | 71.1 / 79 |
| 10 | 82.29 | 84.2 | 91.1 | 0.38 | 21.2 | 71.1 / 79 |
| **稳态** | **82.11** | **84.4** | **91.1** | **0.38** | **21.2** | **71.1 / 79** |

单机交付配置（aceparamgrad2_r4，EP4×DP2，8 条/步）：稳态 **3.46 s**、SM active **95.5%**、DRAM active **97.3%**、MBU **5.07%**、MFU **15.7%**、峰值显存 **70.3 GiB（alloc）/ 78 GiB（设备）**，10 步明细见《临时训练镜像说明》§3.1。

SM/DRAM/MBU 由套件 `s5000_metrics` 在每个节点的 rank 0 采样（双机取两节点均值）；MFU 按本文口径计算；逐卡原始值在 `results/.../metrics_rank*.json`。

## 2. 最终配置（双机交付配置）

| 项 | 取值 | 为什么 |
| --- | --- | --- |
| 并行 | PP=2 × EP=4 × DP=2（16 卡，每段一个节点） | 单机 80 GB 放不下不重算的激活（每卡常驻 62.4 GiB）；跨节点只传 32 MiB/micro-batch 的激活，expert-DP 组留在节点内不走网络 |
| 层数切分 | 首段 18 层（+embedding+音频塔），末段 30 层 | 首段 2 个在飞 micro-batch，18 层是显存硬顶（19 层 OOM）；末段 1 个在飞 |
| 重算 | **两段都不重算**（`--recompute_granularity selective` 仅保留 MoE 以外默认 + 关 core-attention 重算） | 全重算占单机步时 29%；首段窗口化重算实测比不重算更慢（重算真实代价 22 ms/层） |
| micro-batch | 每卡 64（全局 512 条/步，8192 token） | 气泡 (p−1)/m 从 3.1% 降到 1.6%；m=128 实测反而慢 2% |
| MoE 精度 | bf16 router/combine（`--moe_router_dtype none`）、bf16 Adam 矩 | 省每层 512 MiB 中间量和一半 RS 字节；fp32 回退实测更差。**这是数值变更**（路由权重与跨 rank 专家求和在 bf16） |
| 跨节点传输 | 自研 TCP 流水线（`qwen_tcp_p2p.py` + `qwen_gloo_p2p.py`） | MCCL Socket / gloo 从 MUSA pinned 内存发送，CPU 读 pinned 只有 6–124 MiB/s（32 MiB 要 1.8–3.9 s）；RoCE 不可用 |
| 容器 | **`--security-opt seccomp=unconfined`** | 内核 5.15 + runc 1.1.12 下默认 seccomp 强制开 SSB 缓解，步时 +3–4% |

完整启动命令（两台机各自执行，**node 1 先、node 0 后**；`PORT` 每次换一个空闲段）：

```bash
cd /mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
# node 1（10.121.32.17）
TRIAL=qwenpp2_best_$(date +%m%d_%H%M) VARIANT=pp2_best NNODE=2 NODE_RANK=1 MASTER_ADDR=10.121.32.16 \
MB_PER_RANK=64 RECOMP=none EP=4 LAYOUT=uneven3 ROUTER_DTYPE=bf16 SFT_RDMA=0 GLOO_P2P=1 \
NO_COREATTN_RECOMP=1 SECCOMP=unconfined TCP_ASYNC=1 PORT=29870 bash source/launch_pp.sh
# node 0（10.121.32.16），4 秒后
TRIAL=<同名> VARIANT=pp2_best NNODE=2 NODE_RANK=0 MASTER_ADDR=10.121.32.16 \
MB_PER_RANK=64 RECOMP=none EP=4 LAYOUT=uneven3 ROUTER_DTYPE=bf16 SFT_RDMA=0 GLOO_P2P=1 \
NO_COREATTN_RECOMP=1 SECCOMP=unconfined TCP_ASYNC=1 PORT=29870 bash source/launch_pp.sh
```

单机最佳：`TRIAL=… VARIANT=aceparamgrad2 SECCOMP=unconfined bash source/launch_remote.sh`（3.46 s / 15.7%，seccomp 对单机未单独 A/B）。

## 3. 包内容与使用

```
qwen_omni_mfu_20261203/
├── README.md                ← 快速上手
├── REPORT.md                ← 本报告
├── source/                  ← 启动器与全部补丁（原样，NFS source/ 的快照）
│   ├── launch_pp.sh         双机流水线启动器（node 0 负责 stage，node 1 等待 source.sha256）
│   ├── launch_remote.sh     单机启动器
│   ├── start_sft_node.sh    docker run 封装（含 seccomp sed）
│   ├── container_sft.sh / container_sft_pp.sh   容器入口
│   ├── qwen_tcp_p2p.py      TCP 流水线数据面
│   ├── qwen_gloo_p2p.py     把 TCP 数据面接到 Megatron 的 p2p 与流水线链式集合通信
│   ├── qwen_opt_permute_reuse.py  fused permute 复用（11/27 候选）
│   ├── qwen_no_core_attn_recompute.py  关闭 core-attention 选择性重算（可按 stage）
│   ├── qwen_ace_sync.py     ACE 拷贝引擎参数 AG / 梯度 RS（单机最佳用）
│   ├── qwen_ddp_buckets.py  DDP 分桶 + 非首段分桶代理
│   ├── qwen_windowed_moe.py 窗口化 MoE 重算（启动器依赖，交付配置不启用）
│   ├── qwen_skip_rank1.py / qwen_cpu_pin.py / qwen_memprofile.py / qwen_compile.py  工具
│   ├── probe_*.py / run_probe_*.sh   探针（MCCL 重叠、pinned 读速、TCP 聚合带宽、ACE…）
│   └── trace_*.py / pp_stage_wait.py trace 与等待分析
├── base/scripts/            ← run_train_megatron.sh、sft_main.py、回调（启动器的 stage 基底）
├── deps/                    ← ace_alltoall.py、patch_megatron_logits.py、flops_mbu.py
├── docs/                    ← 优化清单.md、优化实验记录.md、MUSA训练优化报告.md、campaign_state.json
└── evidence/                ← 关键 A/B 试验全现场（r26/r27、r32/r33、r49、r61）+ 配对 JSON
```

**部署步骤**（在一台能访问两台机的机器上，NFS 共享目录两台都可见）：

1. 把包解到 `/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/`（`source/`、`base/` 内容按 `trials/base/` 布局：`trials/base/scripts/`），`deps/` 放到 `deps/`。
2. 模型在 `models/Qwen3-Omni-30B-A3B-Instruct`，数据 fixture 在 `fixtures/qwen/manifest.json`（`make_fixture.sh` / `prepare_qwen_data.py` 生成，音频 7282 token + 文本 1024，打包 8192，监督 907 token）。
3. 镜像已 pull（交付的临时镜像，或基底 `registry.mthreads.com/mcconline/training-suite:v2.2.2`）。宿主机直跑模式下可用 `QWEN_IMAGE_ID=<image id>` 让启动器校验镜像 id（不设则跳过）。
4. 两台机 GPU 空闲、`trials/<TRIAL>` 不存在（同名会拒绝启动；容器残留目录用 `mv` 改名）。
5. 按 §2 命令先 node 1 后 node 0；日志在 `trials/<TRIAL>/project/logs/*/train.node{0,1}.log`，步时在 `[s5000_metrics] step=` 行，退出码在 `node{0,1}.exit`。

**启动器开关**（环境变量）：`NNODE/NODE_RANK/MASTER_ADDR/PORT`、`MB_PER_RANK`、`RECOMP=none|selective|moe|full`、`MOE_WINDOW`、`LAYOUT=even|uneven3(18/30)|uneven4(21/27)|uneven5(19/29)|uneven6(16/32)`、`ROUTER_DTYPE=bf16|fp32`、`EP`、`GLOO_P2P=1`、`SFT_RDMA=0/1`、`NO_COREATTN_RECOMP`/`NO_COREATTN_STAGE`、`SECCOMP=unconfined`、`TCP_ASYNC=1`、`TCP_IFNAME`、`ACE`、`BUCKET_ALL_STAGES`、`PARAM_GATHER`、`OFFLOAD`、`TORCH_COMPILE`/`COMPILE_AUDIO`、`QWEN_GLOO_DEBUG`、`PROFILE=1`、`STEPS`。

## 4. 每项优化怎么实现的

### 4.1 跨节点 TCP 流水线（双机的根基）
`qwen_tcp_p2p.py`：每个 rank 与流水线对端建 2 条数据 socket + 2 条控制 socket（每 peer 独立监听口，超时换端口重建，最多 3 次）；发送侧用 pageable 主机内存中转（D2H 1.4 ms / 32 MiB，避开 pinned 慢读），长度帧头 + 4 槽环形缓冲，预读线程 + 后台发送线程；`TCP_ASYNC=1` 时发送前 GPU `clone()`（防源张量被复用），读线程收到后直接 H2D 落到 GPU 环形缓冲并用事件守住槽位释放，主线程只剩 D2D。实测每跳 ~50–90 ms（bond0 8 流聚合 2.5–3.1 GB/s），不在关键路径。`qwen_gloo_p2p.py`：替换 Megatron `_batched_p2p_ops/_p2p_ops`（swift 把它们换成了 group=None 的包装，需在其后装回），返回 list、回写放 `no_grad`；梯度范数/embedding 同步用控制 socket 上的链式 all-reduce/broadcast。

### 4.2 两段不重算 + 18/30 切分
`launch_pp.sh` 里 `RECOMP=none` 删掉 `--recompute_granularity full` 等，`LAYOUT=uneven3` 写入 `--decoder_first_pipeline_num_layers 18 --decoder_last_pipeline_num_layers 30`。首段 2 个在飞 micro-batch × 18 层 ≈ 44 GiB 激活 + 25 GiB 常驻 = 68.7 GiB 峰值，是 80 GB 卡的上限。

### 4.3 关闭 core-attention 选择性重算
`qwen_no_core_attn_recompute.py`：`TransformerBlock.__init__` 后把 `checkpoint_core_attention=False`，反向不再重跑 flash 前向（每层 1.6 ms）；`QWEN_NO_COREATTN_STAGE` 可只关末段。

### 4.4 ACE 拷贝引擎同步（单机最佳）
`qwen_ace_sync.py` + `ace_alltoall.py`：expert-DP 组（2 rank）的参数 All-Gather 与梯度 ReduceScatter 不走 shader MCCL（这套栈上 shader kernel 不能与 persistent GEMM 并发），改用 `mcclAceCommInitRank` 的拷贝引擎通信，对称窗口 2×164 MB，按 rank 集合键控通信器、uid 走 TCPStore 交换。四台五次重复 3.461–3.469 s。**双机流水线里不稳定**（7 次启动，窗口/uid/建连修完后第 2 步停滞），双机配置未启用。

### 4.5 DDP 分桶
`qwen_ddp_buckets.py`：Megatron 在 `overlap_grad_reduce=False` 时把 bucket_size 置 None → 整块 AG；包装 `DistributedDataParallel.__init__` 期间临时报告 overlap_grad_reduce=True 以保留分桶；另发现 Megatron 对 `pp_rank>0` 关闭分桶（`distributed_data_parallel.py:105`），提供 `pp_group` 代理让每段都分桶。实测分桶/全段分桶对双机中性（shader 通信不能与计算重叠），单机保留。

### 4.6 seccomp=unconfined
`start_sft_node.sh` 的 docker run 加 `--security-opt seccomp=unconfined`。宿主机 `Speculation_Store_Bypass: thread vulnerable`，默认 seccomp 容器里是 `thread force mitigated`（内核 <5.16 且 runc 不设 `SECCOMP_FILTER_FLAG_SPEC_ALLOW`）。这是系统级效应，对 CPU 侧有份量的任何训练都适用；四季青已默认等同配置。其它集群先在容器里 `grep -E "Seccomp|Speculation_Store_Bypass" /proc/self/status`。

### 4.7 bf16 MoE combine
`--moe_router_dtype none`（11/27 夜的结论）：省每层 512 MiB fp32 中间量和一半 RS 字节。fp32 回退实测更差（15.5–15.8% vs 17.3%），保留。

## 5. 收益账（同主机 A/B）

| # | 优化 | 前 → 后 | 收益 |
| --- | --- | --- | ---: |
| 1 | 跨节点流水线 + 去掉全重算（双机） | 单机 15.7% → 17.3%（首版 22/26 窗口化） | +1.6 pt |
| 2 | 窗口化重算修复 + 两段不重算 18/30 | 17.3 → 18.1 → 19.9%（m=32，43.6 s） | +2.6 pt |
| 3 | m 32 → 64 | 19.9 → 20.4%（85.6 s） | +0.5 pt |
| 4 | 关 core-attn 重算 | 43.6 → 43.2 s | +0.6–0.9%（噪声边缘，保留） |
| 5 | **seccomp=unconfined** | m=32 43.2 → 42.1 s；m=64 85.6 → 82.1 s | **+0.8 pt** |
| 6 | 异步 TCP 暂存 | m=64 同步 84.9 → 异步 82.1（跨时段，含 ~2% 时段效应） | +1–3% |
| 7 | ACE 拷贝引擎同步（单机） | 3.63 → 3.46 s | +4.8% |

## 6. 否决 / 中性（都有同主机 A/B 或探针）

A2A 分发器（崩/停滞，且 top-8/EP4 下字节量是 AllGather 的 2 倍）、fp32 router 回退（更差）、MCCL 算法/协议/LL128（LL128 数据错、Tree 失败、LL 慢 14×）、梯度 hook copy_、手动 GC、CPU 绑核、400 GbE 路径、流式 TCP 预读（计算受限）、全段分桶+预取（中性）、ACE 接入双机流水线（停滞）、首段窗口化重算配平 21/27（47 s）、19/29（OOM）、core-attn 重算只关末段（不省显存）、优化器 CPU 卸载（pinned 内存卡死）、torch.compile 末段 layer（Dynamo 字节码断言失败）、编译音频塔（无收益 / CUDA Graph 崩溃）、关音频塔检查点（OOM）、m=128（慢 2%）。

## 7. 已知边界与风险

- **数值变更**：bf16 router/combine 与 bf16 Adam 矩是相对 11/27 基线的精度变更，loss 曲线与基线一致（0.437 → 0.011），但没有做长跑收敛对比。
- **TCP 建连**：训练上下文里偶发 accept 不返回（独立探针 3/3 通过，根因未明），已加每 peer 独立监听口 + 超时换端口重建，重试成功后无副作用；每次启动多等 ≤3 分钟。
- **间歇停滞**：单机 ~13%、双机偶尔（r47、r62）在某一步停滞直到 2400 s 容器上限杀掉，与 D2H 同步排空发射队列同类型，根因在 MUSA 栈，重起即可；长跑需要外部 watchdog。
- **异步 TCP**：曾有竞态（r64 NaN），已修并验证（r75 10 步无 NaN）；默认关闭，交付配置显式 `TCP_ASYNC=1`。
- **端口**：网格监听口 = `MASTER_PORT + 200 + local_rank`（±100/200 重试偏移），不要与其它服务冲突（曾与探针服务器 30110 撞车）。
- **时段噪声**：同配置跨 10 小时步时差 1.8%，比较必须在同一时段内配对。

## 8. 为什么单机到不了 20%

- **单机**：每卡常驻 62.4 GiB（参数 14.5 + 梯度 14.5 + fp32 master 14.5 + Adam m/v 14.5 GB 的专家部分 + 稠密 9 GB），留给激活 ~8 GiB 而不重算要 29 GiB → 必须全重算，占步时 29%；MoE token 通信 16%、发射地板 12%、kernel 效率 → 15.7% 是单机当前实测最好。

## 9. 剩余空间（带实测归因）

### 9.1 12/04 凌晨的实测归因（r80–r85，双机 16 卡）

同段对照 r80 = 84.44 s/步（20.6%；两台机比 12/03 凌晨慢约 2.8%，只看同段配对）。r81 取了两段各 rank 0 的 trace：

| 指标 | 首段 | 末段 |
| --- | ---: | ---: |
| GPU 空转 / 步跨度 | 18.8 s / 86.0 s（22%） | 16.0 s / 86.0 s（19%） |
| 其中流水线等待（`DtoH → HtoD` 间隙） | **9.1 s**（46 次，均 199 ms） | **9.0 s**（53 次，均 170 ms） |
| 每微批周期（中位） | 656 ms（fwd 槽）+ 420–530 ms（bwd 槽） | **1121 ms** |
| 周期内空转（中位 / 均值） | 9.8% / 21.6% | 8.2% / 17.5% |
| 最慢 10% 的周期吃掉的时间 | 19%（含 7.3 s 空转） | 15%（含 5.3 s 空转） |

两段的**计算量已经平衡**（首段忙 1.05 s/微批、末段 1.10 s/微批），所以剩余差距不是切层不均衡，而是：**稳态 8–10% 的流水线依赖等待 + 尾部 10% 的慢周期**（每次 1.0–2.7 s 的纯停顿、两台机同时出现，合计 5–7 s/步）。

已排除：数据侧并行度（worker 2→8 反而慢 4%，r85）、音视频解码（8 条样本特征提取 0.63 s，但 worker 能喂上）、传输带宽（bond0 与 400 GbE 无差别）。要拿 25%（需 69.5 s/步）就得消掉这部分等待与尾部停顿。

### 9.2 根因：每层一次主机同步把 CPU/GPU 流水深度压到 12 ms（12/04 实测）

r91 给那次 `tokens_per_expert` 的 `.cpu()` 加了计时：**平均 12.2 ms/次**（5248 次累计 64.0 s，最大 883 ms）。首段每步 1152 次 → **14.1 s**；末段每步 1920 次 → 约 23 s（同机制推断）。步时与对照一致（83.3/81.8/85.9 s），说明这不是计时开销。

机制（r92 把两部分分开测了）：首段 dispatch 全程 12.23 ms，其中同步 **11.54 ms**、其余 Python/张量操作只有 **0.69 ms**；末段 6.98 ms 里同步 6.42 ms、Python 0.56 ms。所以**优化 Python 没有空间**，代价全在"`.cpu()` 必须等 GPU 排到拷贝点"。它真正的危害是**每层把 GPU 队列排空一次**，于是跨节点传输的延迟每一层都被完整暴露——这正是 trace 里 19–22% 空转（`DtoH → HtoD` 间隙均 170–200 ms）的来源。

**收益上限**：去掉每次同步（首段 −13 s、末段 −12 s 的主机阻塞），步时 83 → 62–69 s，**MFU 25–28%**。可直接交给 TE/MThreads 的接口规格见 `docs/设备端m_splits_需求规格.md`（含期望 API 形状、验证判据、同样值得修的 fp8，以及已排除路线的清单）。实现的唯一干净路径是让 TE 的 grouped GEMM 接受**设备端 `m_splits`**（当前是 host `List[int]`，`torch.split` 消费）；"固定容量 + 掩码"会引入 token 丢弃或多算，不建议。这条已作为对 MThreads 的主要修复需求记录。

### 9.3 kernel 层的预算（每层每 micro-batch 末段 44 ms）

token AG/RS ~12 ms（bf16 ReduceScatter kernel 47 GB/s，fp32 版 147 GB/s → 追平可 −6 ms）、专家 GEMM 逐专家发射 191 次 8.5 ms（grouped 单次发射 −3 ms）、FlashAttention 7.5 ms（bwd 48% 峰值 → −2.5 ms）、发射地板 ~10 ms（每层 `tokens_per_expert` 回传 CPU：TE 的 `m_splits` 是 `List[int]`，结构性要一次 D2H，需改 TE 才能去掉）。全部做到 44 → ~28 ms；做到一半即过 22%。首段另有音频塔 ~3000–4000 个 µs 级 kernel（HF 实现，参数显式训练，反向不可省）。

### 9.4 分子复核：250.64 TFLOP/序列 已含音频塔，塔本身效率只有其它的 1/3

用 `flops_mbu.py` 复核（本模型的真实形状）：前向 **83.55 TFLOP/序列**（decoder 71.69 + 音频塔 11.85），fwd+bwd = ×3 = **250.64 TFLOP/序列** ✓ 与 MFU 分子一致，**音频塔占 FLOPs 的 14.2%**。

时间侧的对照：音频塔在首段前向里约 **0.26 s / 0.635 s = 41%** 的时间，却只占 14.2% 的 FLOPs → **塔的算力效率只有其它部分的约 1/3**（HF 逐算子实现，3000–4000 个 µs 级 kernel）。这是 kernel 侧的又一个具体目标（融合 conv/attention，或把塔的 32 层换成 Megatron 的实现）；注意塔的参数是显式训练的（`--trainable_parameters visual.audio_tower`），不能靠预计算特征绕开。

### 9.5 FP8：硬件能跑、栈不能跑（12/04 实测）

单卡实测：bf16 GEMM 376 TFLOP/s（手册峰值 460 的 82%；12/06 复测方阵 16384³ 可达 410，即实测峰值的 92%，说明大 GEMM 上硬件不是瓶颈）；`torch._scaled_mm` fp8 **715 TFLOP/s（bf16 的 1.9 倍）且数值正常**；但 TE 的 fp8 集成在这套 MUSA 栈上是坏的——`te.Linear` 0.51×、`te.GroupedLinear` 0.39×（都更慢）且输出 NaN；整模型 `--fp8_format e4m3` 直接崩在 `training_musa_adaptor` 的 `rmsnorm_fwd`（`Float8TensorStorage` 无法转换）。

含义：**fp8 是唯一能一次性把 MFU 抬到 25–28% 的路**（GEMM 占步时约一半，1.9× → 步时 −20~25%），但前提是 MThreads 修 TE/MUSA 的 fp8 路径；框架层绕不过去（我们的层拿不到比 TE 更底层的 fp8 GEMM 入口）。已把两条实测数据与崩溃栈写进 `docs/优化实验记录.md`，可作为 MThreads 侧的修复输入。

### 9.6 MUSA 栈自带的四个"捷径"也都不行（12/04 早晨，r93–r97）

同段对照 84.4/85.3 s。逐个实测：**zero-bubble**（titan 的 `zbb_light`）因 API 版本不符无法使用（`ImportError: recv_forward`，为旧版 Megatron 写的，移植需重写 schedule）；**DeepEP-over-ACE 分发器**能跑通但稳态 **104.5 s（慢 25%）**，EP4 + 每微批 8 条的小消息走 ACE all-to-all 不划算；**titan 的 MUSA 内核补丁组**中性（84.6 s）；**titan 的 `USE_MUSA_MOE`** 中性偏负（85.2 s，D2H 同步仍在 12.75 ms/次）。

另外一个事实：r1–r92 跑的都是**未打 titan 补丁的原生 Megatron**（`import musa_titan` 从未被调用）。现在四个入口都试过，这个形状上没有免费增益。新增旋钮 `FP8`/`ZERO_BUBBLE`/`DEEPEP_ACE`/`TITAN_PATCH` 与探针已进仓库，换栈或换卡可直接复测。

### 9.7 已实测否决的新路（12/04）

- **更深的 dataloader 并行**（`DL_WORKERS=8 DL_PREFETCH=4`，r85）：87.85 s，比对照慢 4%。
- **显式虚拟流水线**（`VP_LAYOUT='Et*8|t*12|t*10|t*18L'`，每卡层数不变、hop 更细）：r86 因 p2p 返回类型契约失败（Megatron `_communicate` 在 `batch_p2p_comm=false` 时要 dict、且每个方向是单个可 `wait()` 句柄），补丁已修（`QWEN_P2P_DICT=1` + `_HandleSet`）；r89 跑进模型后 **OOM**（已分配 76.93 GiB）——interleaved 每卡两个虚拟块在飞，激活约为 18/30 的 4/3，80 GB 放不下。结论：需要更小每卡层数（破坏平衡）或更大显存，当前不可行；补丁保留，换卡后可直接用。

## 10. 证据索引

- `docs/优化实验记录.md`：r1–r87 逐条（配置、步时、结论、探针路径）；12/04 凌晨一节是上面 9.1 的原始记录
- `docs/优化清单.md`：采纳 7 项 / 否决 20 项一页表
- `docs/MUSA训练优化报告.md`：分析与 12/03 归因修正
- `evidence/`：r26/r27（m=64 对照）、r32/r33（m=32 对照）、r49（seccomp m=32）、r61（seccomp m=64）全现场 + 配对 JSON；NFS `collect/pp/` 另有 97 个试验归档，12/04 的 r80–r87 在 `trials/`
- trace 工具：`trace_idle_gaps.py`（空转归因）、`trace_idle_attribution.py`（空转里的 CPU 算子）、`trace_gap_ops.py`（大间隙的外层 CPU 算子与参数）、`trace_cycle.py`（周期结构）、`trace_cycle_dist.py`（周期/空转分布）、`pp_stage_wait.py`（两段互等）、`trace_cpu_op_owner.py`（kernel → CPU 算子）
