# MUSA 训练优化报告 · 2026-12-01

Qwen3-Omni-30B-A3B 单机 8 卡 EP4 全参 SFT，training-suite v2.2.0（`01bdabb0856a`，不换镜像），4 台 S5000（10.121.32.16 / 32.17 / 32.20 / 33.6）全部投入。目标 MFU 20%（2.73 s/步）。

## 结论

- **复现**：11/27 结果在 4 台新机器上复现，四个试验偏差 ≤0.3%（基线 4.199 / 4.201 s，候选 3.629 / 3.637 s）。
- **优化**：expert-DP 组的参数 All-Gather 与梯度 ReduceScatter 改走拷贝引擎后，**3.461–3.469 s，MFU 15.7%**，同主机吞吐 +4.7%～+5.3%（四台机五次重复一致）。叠加后的配置：融合重排 + 参数 overlap + 160M 分桶 + `qwen_ace_sync`（参数 AG、梯度 RS 走 ACE，只搬对端那一半）。
- **根因级发现**：这套 torch_musa/MCCL 上 **shader MCCL 集合通信与计算不能重叠**——放到独立侧流仍完全串行（GEMM 是 persistent kernel，占满全部 SM）；Megatron 的任何 overlap 开关都无效，11/27 "参数 overlap 省 0.27 s" 其实来自避免重算里的重复 AG。拷贝引擎（`mcclAceCommInitRank` + `mcclAllToAllv`）是唯一能与计算并行的通道，11/27 梯度重叠的设备 abort 在 ACE 路径上没有复现（两次 10 步全程正常）。
- **上限**：同 workload、同镜像下推算约 **3.2–3.3 s ≈ 17%**。20% 需要 workload 形状变化（每卡 2 条 / 更长序列，80 GB 显存当前放不下）或 kernel 级工作（GEMM 效率、启动开销地板）。

## 验收口径

与 11/27 相同：单机 8 卡 EP4、TP/PP/CP=1、8192 tokens（音频 7282 / 监督 907）、每卡 1 条、BF16 Adam 动量、profiler 关、10 步；step 6–10 每步取 8 rank 中最慢者再取均值；MFU 分母 460 TFLOP/s/卡，分子 250.64 TFLOP/序列。配对比较用 `optimization_evidence/compare_trials.py`（同主机断言 + 数值门）。新参考 c3@32020 = 3.625 s、c4@33006 = 3.650 s（该机偏慢 0.7%）。数值门：所有试验（含候选 A/A）都在第 1–3 步超限，与 11/27 一致，本轮只记录不否决；loss 轨迹各试验同区间（0.435 → 0.009–0.014）。

## 试验

| 试验 | 主机 | 配置 | 稳态步时 | MFU | tokens/s | 同主机对照 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| fusedperm_param_c1 / c2 | 32017 / 32016 | 11/27 候选（复现） | 3.629 / 3.637 | 15.01 / 14.98% | 18,059 / 18,020 | 参考 |
| fusedperm_param_c3 / c4 | 32020 / 33006 | 候选（新参考） | 3.625 / 3.650 | 15.03 / 14.93% | 18,081 / 17,957 | 参考 |
| bucket160m_b1 | 32016 | 候选 + 160M 分桶（shader MCCL） | 3.660 | 14.89% | 17,907 | −0.63% |
| bucket40m_b1 | 32017 | 候选 + 40M 分桶 | 3.749 | 14.53% | 17,482 | −3.19% |
| aceparam_r1 | 32016 | 候选 + 分桶 + 参数 AG 走 ACE | 3.570 | 15.26% | 18,359 | +1.88% |
| aceparamgrad_r1 / r2 | 32017 / 32016 | 参数 AG + 梯度 RS 走 ACE（v1，全量拷贝） | 3.491 / 3.501 | 15.61 / 15.57% | 18,771 / 18,722 | +3.94% / +3.89% |
| aceparam2_r1 | 32017 | 仅参数 AG（v2，只搬对端） | 3.580 | 15.22% | 18,305 | +1.36% |
| **aceparamgrad2_r1 / r3 / r4** | 32016 / 33006 / 32020 | **参数 AG + 梯度 RS 走 ACE（v2）** | **3.469 / 3.465 / 3.461** | **15.71 / 15.73 / 15.74%** | 18,892–18,936 | **+4.84% / +5.34% / +4.73%** |
| aceparamgrad2_b320_r1 / r2 | 32016 / 33006 | 同上，320M 桶 | 3.453 / 3.469 | 15.78 / 15.71% | 18,981 / 18,892 | +0.47% / −0.12% vs 160M（噪声内） |

失败现场（保留）：`aceparam_b1` 对称窗口按首个桶组定尺、遇大桶组崩溃（exit 1）；`aceparamgrad_b1` 每桶一块对端缓冲等 backward 末尾才相加、显存顶到 81 GB 第 2 步停滞（exit 137）；`aceparamgrad2_r2` 启动时 NFS 瞬断、启动器未留日志。三处都已修正并有单元验证（`test_ace_sync.py`：AG 与 RS 两条路径与 `torch.distributed` 逐位一致）。

## 根因与证据链

1. **分桶无效**（bucket160m/40m）：AG 总字节不变、仍全暴露，桶越多越慢。
2. **MCCL 不能与计算重叠**（`probes/probe_mccl_overlap_ars{1,0}.log`）：160 MB All-Gather 6.7 ms、45 ms GEMM 循环，async 派发后计算 52.5 ms ≈ 两者之和；计算先入队再派发 52.7；**独立侧流 52.4**——4 组 rank 次一致。传输是 P2P/IPC over PCIe，24 GB/s 已近上限。GEMM kernel 名带 `persis`。
3. **拷贝引擎能重叠**（`probes/probe_ace_overlap_ars1.log`）：同一交换走 ACE，52.1 → **47.9 ms**，计算先入队再派发则不重叠——必须保持 Megatron 的"派发在先、下一层再等"的预取顺序。
4. **Trace 分解**（`trace_rollup_aceparamgrad2_rank0.json`）：暴露的集合通信 1.17 → **0.58 s**（expert-DP 参数 AG 0.265 → 0.005、梯度 RS 0.270 → 0.022），剩下 EP4 组 token AG 0.29 + combine RS 0.26。ACE 交换 0.41 s 拷贝引擎时间只有 0.12 s 与 kernel 并行；暂存拷贝（708 片、50 ms）和窗口带宽（660 GB/s，`probe_d2d.log`、`probe_window_copy.log`）都不是瓶颈。GPU 真空白转 0.16 s，其余 0.23 s 是两万多个 kernel 之间 <0.3 ms 的启动间隙。
5. **路由计数同步去不掉**：`dispatch_postprocess` 必须先 `.cpu()` 取行数，TE 原生 fused permute 也要求 int 的 `num_out_tokens`；#6 只剩 0.05 s 空间，降级。

## 剩余杠杆（同 workload、同镜像）

| 杠杆 | 预计 | 状态 |
| --- | --- | --- |
| MCCL 算法/协议/通道/缓冲区（#4） | 0 | **否决**。默认 Ring/Simple 是唯一正确的快路径；LL128（`MCCL_PROTOS=1`）快 8× 但所有尺寸数据全错、根本没搬数据；LL 慢 14×；Tree 失败；减通道更慢。**任何试验不得开 LL128** |
| 梯度 hook `copy_` 代替 `add_`（#2） | +0.05%～0.68% | **噪声内**，4 次干净运行无退化，可选不计收益 |
| 手动 GC（#7） | 净零 | **否决**。四台 +0.90 / +1.05（对 v1）/ −0.63 / −0.20%，GC 不是小空隙来源 |
| ACE 派发批量化（减每桶组 CPU 同步） | −0.01～0.02 s | 可做，收益小 |
| token 分发 3 次 AG 合并（map/probs/hidden） | −0.04 s | 可做，有布局风险 |
| 8-rank dense 组走 ACE | −0.02 s | 可做，收益小 |
| EP4 组 token AG/RS 0.55 s | 藏不住 | 无预取距离（MoE 输入依赖注意力输出） |
| 重算重复的 dispatch 0.27 s | 藏不住 | 保留聚合结果需 +3～7 GB，80 GB 卡放不下 |
| kernel 启动地板 0.23 s | — | 需 CUDA Graph / 算子融合 |
| GEMM 0.92 s（43% 效率） | −0.15 s | TE/MUSA kernel 级；**Trace 发现每层每步 283 个 GEMM 发射、两种形状各 1518 次 ≈ 逐专家反向循环**，`te_general_grouped_gemm` 在 C++ 里、无开关，移交 kernel 团队 |
| workload 形状（每卡 2 条 / 16k） | 摊薄 ~0.5 s 固定开销 | mb2 在 80 GB 上 OOM；需与京东对齐 20% 所在口径 |

## 多机流水线战役：用 4 机 32 卡摊开显存去掉重算（12/02）

没有 96 GB 卡，用户要求用多卡分摊。跨节点 expert-DP 布局每步要在节点间换 ~35 GB 梯度，ACE 跨节点报 `mcclCommWindowRegister rc=1`，于是改用**流水线并行（PP）跨节点**：节点间只传激活（32 MiB/micro-batch），重算可以去掉，代价是气泡 (p−1)/m。

跨节点通信连踩三坑，全部实测定位：① MCCL 的 RoCE 传输在 8 rank/节点下初始化即 `stack smashing detected`（换 HCA、关 GDR 都无效）；② MCCL Socket 的 32 MiB 点对点要 1.8–3.9 s；③ **根因是这套 MUSA 栈上 CPU 读 pinned 主机内存只有 6–124 MiB/s**——gloo、MCCL Socket 和最初的 TCP 中转全被它拖住，而裸 TCP 在 bond0 有 2.6 GB/s。改成 pageable 内存中转 + 持久 TCP socket（`qwen_tcp_p2p.py`）后 32 MiB 约 25–40 ms，m=2 的步时从 9.4 s 降到 3.29 s。

显存账修正：每层每个 micro-batch 的激活 EP8 下 1.5 GiB、EP4 下 0.87 GiB（此前估小 4 倍）；1F1B 在飞数首段 = p、末段 = 1。因此 PP2/PP4 不重算均在 stage 0 第 2 步 OOM，最终用 **Pipedream 窗口化 MoE 重算**（只让在飞最久的 micro-batch 重算，末段永不重算，`qwen_windowed_moe.py`）把峰值压到 58 GiB。

| 配置 | 卡 | 全局 batch | 步时 | MFU |
| --- | ---: | ---: | ---: | ---: |
| 单机 EP4×DP2 ACE（上一轮最佳） | 8 | 8 | 3.46 s | 15.7% |
| PP2×EP4×DP2 22/26，窗口化 moe 重算 N=1，m=16（12/02 凌晨，末段重算 bug 未修） | 16 | 128 | 25.3 s | 17.2–17.3% |
| PP2×EP4×DP2 20/28，窗口化重算（修复后），m=16 | 16 | 128 | 24.0 s | 18.1% |
| **PP2×EP4×DP2 18/30 两段不重算，m=32（两对主机）** | 16 | 256 | 43.6–43.9 s | **19.8–20.0%** |
| **PP2×EP4×DP2 18/30 两段不重算，m=64（两对主机；400 GbE 与 bond0 无差）** | 16 | 512 | **85.6–86.0 s** | **20.3–20.4%** |
| PP4×EP4×DP2 12/12/12/12 窗口化重算 N=1，m=64 | 32 | 512 | 68.0 s | 12.8% |
| PP2×EP4 全量 moe 重算 | 16 | 128 | 26.3 s | 16.6% |
| PP4×EP8 不重算（m=8） | 32 | 64 | 8.7 s | 12.5%（m=64 推算 19.8%，实测 OOM） |

**结论（12/02 午间，目标改为双机 22% / 4 机 20%）**：双机实测上限 **20.4%**（PP2×EP4×DP2 18/30 两段不重算，m=64，两对主机一致，400 GbE 与 bond0 无差别）；每段每 micro-batch 1.31 s 就是 30 层 × 44 ms 的计算本身，与单机每层成本一致，所以 22% 的差距在 kernel 级（GEMM 效率、启动地板、token 通信等待），框架层已无杠杆。4 机 **12.8%**（PP4×EP4×DP2 窗口化重算，m=64）：3 个段边界的 TCP 传输（8 rank × 32 MiB 挤 bond0 ≈ 128 ms/跳）串行在关键路径上；RoCE 本可解（2.3 ms/跳）但 MCCL 2.11.4 的 IB 初始化在单节点多于 1 个进程时必崩。到 4 机 20% 需要 MCCL 修复多进程 IB 初始化，或给 33.6 打通 400 GbE 路由（仍只到 ~17%），或允许流水线张量压缩。

## 12/02 晚终局与 kernel 侧交付清单

**最终数字**：双机 **20.4%**（m=64）/ 19.9%（m=32），加关 core-attn 重算约 +0.8%；单机 15.7%；4 机 12.8%。双机目标 22% 差 1.6 个点，差距全部在 kernel 层。

12/02 晚间的两个收尾试验：全段参数分桶（r46）中性偏负（44.0 vs 43.2 s）——shader MCCL 无论整块还是分桶都不能与计算重叠；分桶 + ACE（r47）窗口两段开成、第 1 步通过后第 2 步停滞，ACE 在双机流水线上累计 7 次启动未能稳定，停止。

**每层每 micro-batch 的 44 ms（双机 stage 1，不重算）拆到 kernel 级，附实测与预算：**

| 项 | 实测 | 问题 | 预算 |
| --- | ---: | --- | ---: |
| token AllGather/ReduceScatter（MCCL） | ~12 ms | 每 pass 收 96 MiB、发 96 MiB，字节量是 AllGather 分发器的下限（top-8/EP4 下 A2A 字节更多）；但 **bf16 ReduceScatter kernel 只跑 47 GB/s，fp32 版 147 GB/s** | bf16 RS 追平 fp32 → **−6 ms** |
| 专家 GEMM（TE GroupedLinear） | 8.5 ms | 前向 64 次 + 反向 128 次逐专家发射，FLOP 效率 ~50%；dense GEMM 同卡 85% | 真正的 grouped kernel（单次发射、持久化）→ **−3 ms** |
| FlashAttention | 7.5 ms | bwd 4.3 ms 约 48% 峰值，fwd 3.2 ms | 到 75% → **−2.5 ms** |
| 发射地板 | ~10 ms | 每层 D2H 同步（`tokens_per_expert` 回传给 `m_splits`）排空发射队列 + 280 次 kernel 发射；逐元素/norm/拷贝 ~250 个小 kernel | 设备侧 m_splits + fused RMSNorm+残差 + fused permute → **−5 ms** |
| permute/unpermute、norm、残差等 | ~9 ms | 记忆带宽型小 kernel | 融合 → −2 ms |

全部做到：44 → ~28 ms，MFU ~32%；做到一半即过 22%。另两条移交：**MCCL 2.11.4 的 NET/IB 初始化在单节点多进程时崩溃**（4 机 20% 的前提，复现探针 `probe_mccl32.py`）；**MUSA pinned 主机内存 CPU 读速 6–124 MiB/s**（影响所有用 pinned 缓冲的用户态传输：gloo、MCCL Socket）。

## 12/03 凌晨：seccomp 线索与归因修正

**数字**：双机 **21.23%**（m=64，82.1 s，`seccomp=unconfined`，r61）；m=32 20.7%（42.1 s，r49）。对 12/02 的 20.4% +0.8 pt，全部来自一个容器参数。

**根因（实测）**：宿主机内核 5.15 + runc 1.1.12。宿主机 `Speculation_Store_Bypass: thread vulnerable`（SSB 缓解关），但**默认 seccomp 的容器里是 `thread force mitigated`**——装了 seccomp 过滤器而 runc 没设 `SECCOMP_FILTER_FLAG_SPEC_ALLOW`，内核 <5.16 不自动放开；`--security-opt seccomp=unconfined` 恢复与宿主机一致。之前 70+ 个试验都带着 SSB 缓解跑。**建议所有训练容器加这个参数**（零成本，对 CPU 密集的发射路径 +3–4%）。

**12/02 深夜到 12/03 凌晨试死的路**（都有同主机 A/B 或 trace 证据，详见 `优化实验记录.md`）：首段加层的所有途径（窗口化重算、core-attn 重算只关末段、优化器 CPU 卸载）、异步 TCP、torch.compile 末段 layer 与音频塔、关音频塔检查点、400G 口。双机 18/30 的 1:1.67 切分是 80 GB 显存下的结构性结果。

**归因修正**（替换 12/02 的"末段 30 层是瓶颈"）：用带 debug 的运行量两段互等时间——两段算力基本打平（等待差 10 ms），传输链不在关键路径（400G 让末段等待从 111 ms 降到 3 ms，步时不变）；两段 GPU 忙碌只有 ~70%，末段每 micro-batch 忙 1.02 s、周期 1.25 s，首段 0.7 s；空转主要在段内部：末段 ~0.13 s（每层 D2H 同步后的发射地板），首段 ~0.3 s（音频塔 ~3000–4000 个 µs 级 kernel + 其余未完全归因）。主线程 Python 算子只占 9–12%，CPU 不是瓶颈。

**异步 TCP 的正确性问题**（r64）：r51–r63 默认开的异步暂存有两处竞态（发送线程拷贝期间源张量可被复用；接收侧 D2D 刚入队就释放环槽），m=8 时撞出 NaN 梯度。已修（发送前 GPU clone、事件守住槽位）并默认关闭；这些试验的数字与同步对照一致（r49 42.06 vs r51 41.90），结论不变。

## 为什么 20% 在这台硬件上到不了

Trace 按阶段切开：前向 0–1.07 s，**反向阶段 1.07–3.08 s = 2.0 s**（重算一遍前向 ~1.0 s + 真正的反向 ~1.0 s），optimizer 0.44 s。**全重算占步时 29%**；去掉它就是 ~2.46 s ≈ 22%。它去掉不了是因为显存：每卡常驻 62.4 GiB（专家参数 14.5 + 梯度 14.5 + fp32 master 14.5 + Adam m/v 14.5 GB，稠密 9 GB，与日志 `memory(GiB) 62.24` 吻合），反向阶段峰值留给激活的只有 ~7.9 GiB，而不重算需要 ~29 GiB。不动精度的腾挪手段都算过：bf16 master 会吞掉 1e-5 的更新、CPU offload 每步 1.25 s、muon/lion 只省 7.25 GB 且换配方、EP8 通信翻倍、Adafactor 这版没有。

剩余三块也都在框架之外：EP4 token 通信 0.55 s（MoE 输入依赖注意力输出，无预取距离）；kernel 启动地板 0.4 s（两万多个 kernel；CUDA Graph 与 ACE 的 ctypes 路径不兼容）；GEMM 43% 效率（逐专家反向循环）。**3.46 s / 15.7% 是 80 GB 卡 + AdamW 下的实际上限（约 16%）。到 20% 的两条路：≥96 GB 显卡去掉重算 → ~22%；或 kernel 侧修 grouped 反向 / 启动开销 / LL128 → 最多 ~17%。**

## 证据与复现入口

**稳定性**：今日 30+ 次 10 步运行中出现 2 次间歇性停滞（`gcopy_r2`@32017 第 4 步、`gc_r4`@33006 第 6 步，≈13%），停滞点与 11/26 记录一致——主线程在 MoE 路由计数 `local_map.sum(dim=0).long().cpu()` 处等 GPU，上游根因未定位，需移交驱动/MUSA 侧；长跑前必须解决。**不要用 SIGUSR1/faulthandler 给停滞试验取栈**（rank 0 收信号即段错误；`pkill -f` 还会杀掉 torchrun）。启动器已改为 `setsid nohup` + 延时关通道，修复了 SSH 会话刚关闭时启动器无痕死亡的问题。

- 本地：`20261201/实验记录/<trial>/`（20 个试验全现场 + `summary_wave*.txt` + `collect.sha256`）、`20261201/optimization_evidence/`（`comparisons/` 17 份配对 JSON、`probes/` 7 份探针日志、Trace 分解与三个分析脚本、`campaign_state.json`、`numerical_gate.json`）、`20261201/优化实验记录.md`、`20261201/优化计划.md`、`20261201/复现结果.md`。
- 远端：`/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201/`（models 66 GiB、deps、fixtures、trials、source、collect），4 台同挂。下一试验：`TRIAL=… VARIANT=aceparamgrad2 PORT=… bash source/launch_remote.sh`。
- 本地工具：`20261201/scripts/fleet.py`（4 台探测/执行/SFTP）、`summarize.py`（原口径复算，已在 11/27 原试验上验证）。
