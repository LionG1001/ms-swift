# Qwen3.6-35B-A3B 双机 InsQABench 16K SFT

本例使用两台各 8 卡的 S5000 做 BF16 SFT，训练语言模型并冻结视觉组件。输入使用 InsQABench commonsense 训练集，打包至 16,384 token，保留原始问答边界和监督标签。

## 准备环境和数据

在能够访问集群的控制端准备 Bash 4.3+ 和 kubectl。两个训练 Pod 应为 Ready，属于同一 Deployment，容器名为 `main`，启用 `hostNetwork` 并在同一路径挂载共享盘。

使用验收镜像 `harbor.mthreads.com:4433/his-test/training-suite:v2.2.2`，双机复测使用 3.3.8-server 驱动。`QWEN36_MEGATRON_STACK` 指向交付环境中的 `ms-swift`、`Megatron-LM`、`mcore-bridge`、`megatron-lm-musa-patch` 四个目录的共同父目录。将 `QWEN36_SWIFT_DEPS` 指向两端可导入的 qwen-vl-utils 0.0.14 目录。

控制端的代码检出用于运行启动脚本。训练进程从 hostfile 指定的框架目录导入 Python 包。选择 MATE 或分段 FlashAttention 配方时，确认训练端的 ms-swift 含本分支 `swift/model/models/qwen.py` 中的 packed Q/K 支持。新建独立框架目录时，先在两端可读的共享位置检出本分支为 `ms-swift`，再放入交付环境中已适配的另外三个框架目录。使用指向已适配目录的符号链接时，两端也要能访问链接目标。

在能写入共享盘的机器上，从本示例目录运行准备脚本。把路径改为实际共享根目录，并与 hostfile 中的 `QWEN36_ROOT` 一致。脚本会复用已有模型和数据，缺少时下载固定版本，并检查文件。使用其他模型目录时，可将其作为第二个参数传入，与 `QWEN36_MODEL_DIR` 一致。 [模型来源](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [数据集](https://huggingface.co/datasets/JaneDing2025/InsQABench)

```bash
bash prepare-inputs.sh /workspace/qwen36
```

下载需要 Hugging Face CLI 和共享目录写权限。脚本会创建共享运行目录，并记录模型检查通过的状态。若模型已放在其他目录，可执行 `bash prepare-inputs.sh /workspace/qwen36 /workspace/models/Qwen3.6-35B-A3B`。已有训练文件放在其他位置时，在 hostfile 增加 `# env INSQABENCH_TRAIN_FILE=/实际路径/commonsense_train.json`，使用同一份固定数据。

启动时自动把原始 `commonsense_train.json` 的 8,922 条记录转成 Swift 消息，并生成 `messages.jsonl` 与 `data-manifest.json`。Swift 在训练进程内完成编码与打包。

## 用 hostfile 启动

在示例目录复制模板，并确认 kubectl 指向目标集群。

```bash
cp -n hosts.2node.example hostfile
kubectl config current-context
```

填写命名空间、Deployment、共享盘、模型、框架和依赖路径。用 `kubectl -n <namespace> get pods -o wide` 核对两个 Ready Pod 的 IP 和名称，替换模板最后两行，第一行是 rendezvous 节点。网卡或端口需要调整时，可在 hostfile 中增加 `MCCL_SOCKET_IFNAME` 或 `MASTER_PORT`。

| 配方 | 启动脚本 |
| --- | --- |
| 默认推荐 PP1/EP8，重算前 39 层 | `launch.sh` |
| PP1/EP8，保留第 32、36、40 层全注意力激活 | `launch-retained-activations.sh` |
| PP4/EP4，按 10/11/11/8 切分解码层 | `launch-pp4-ep4.sh` |

三个入口共用同一份 hostfile，默认都是 20 步。用 `--steps N` 同时设置训练步数和学习率衰减步数。先用 `--dry-run` 检查节点、路径和生效配置，这一步只解析本地配置。正式启动时，脚本检查 Pod 归属、镜像、共享路径、网络端口和 GPU 空闲状态。

```bash
bash launch.sh --dry-run --steps 100 hostfile
# 按配方和步数选择训练命令
bash launch.sh hostfile
bash launch.sh --steps 100 hostfile
bash launch-retained-activations.sh --steps 100 hostfile
bash launch-pp4-ep4.sh hostfile
```

## 分段 FlashAttention 和词表统计量复用

用原生 GQA 和词表统计量复用的配方做 20 步复测。它使用 TP1/PP1/CP1/EP8、MBS1、GBS128 和 ACE。分段 FlashAttention 使用原始问答边界。词表头按 4,096 个监督位置分块，反向重算 logits 时复用前向的 FP32 交叉熵统计量。

```bash
bash launch-mate-packed-fa3-native-ce-stats.sh --dry-run --steps 20 hostfile
bash launch-mate-packed-fa3-native-ce-stats.sh --steps 20 hostfile
```

各入口沿用同一份 hostfile。按测量目的选择一条命令。

| 配方 | 启动命令 |
| --- | --- |
| Packed SDPA 和 MATE 专家行数缓存 | `bash launch-mate-cache-expert-counts.sh hostfile` |
| FA2，展开 K/V | `bash launch-mate-packed-fa2.sh hostfile` |
| FA2，原生 GQA | `bash launch-mate-packed-fa2-native.sh hostfile` |
| FA3，展开 K/V | `bash launch-mate-packed-fa3-expanded.sh hostfile` |
| FA3，原生 GQA | `bash launch-mate-packed-fa3-native.sh hostfile` |
| FA3，原生 GQA 加词表统计量复用 | `bash launch-mate-packed-fa3-native-ce-stats.sh hostfile` |

节点使用镜像中的 `flash-attn` 或 `flash-attn-3` varlen 接口。换到其他镜像时，先确认两个 Pod 都有相应实现。训练结束后，`summary.json` 记录注意力后端、词表路径的调用次数，以及 460T 和 500T 两种 MFU 口径。

## 已验证的独立优化配方

以下脚本使用同一份 hostfile，默认跑 20 步。用 `--steps N` 可调整步数。

| 启动命令 | 生效配置 |
| --- | --- |
| `bash launch-bf16-adam-moments.sh hostfile` | Adam 两份动量用 BF16，主权重保持 FP32。 |
| `bash launch-swift-packed-qk.sh hostfile` | 保留 Swift 的分段卷积，向 FLA 传入未复制的 Q/K 头。 |
| `bash launch-swift-mate-prefill.sh hostfile` | Q/K 去重并启用 MATE TileLang 的 GDN 前向，反向沿用 FLA。 |
| `bash launch-balanced-experts.sh hostfile` | 在 MATE 配方上重排每层的逻辑专家位置，保留每卡 32 个专家。 |
| `bash launch-balanced-experts-triton-backward.sh hostfile` | 在专家重排配方中启用 S5000 的分段 GDN 反向 tile。 |
| `bash launch-balanced-experts-te-rmsnorm.sh hostfile` | 串行 ACE，启用零中心 RMSNorm 融合及 BF16 Adam 动量。 |
| `bash launch-colocated-experts.sh hostfile` | 使用按共同路由关系划分的专家位置，仍保留每卡 32 个专家。 |
| `bash launch-packed-ep-staging-overlap.sh hostfile` | 使用 Megatron 1F1B 重叠调度和 ACE 单缓冲，并同步发送缓冲区的复用。 |
| `bash launch-packed-ep-fla-rmsnorm.sh hostfile` | FLA 零中心 RMSNorm 配合 ACE 单缓冲重叠，用于短测。 |
| `bash launch-balanced-experts-retain-gdn.sh hostfile` | 组合专家重排、GDN 调优、BF16 动量和 8 层 GDN 激活保留。 |
| `bash launch-retained-gdn-te-rmsnorm.sh hostfile` | 保留 8 层 GDN 激活并融合零中心 RMSNorm。 |
| `bash launch-retained-gdn-state.sh hostfile` | 在串行 ACE 配方的重算阶段，由 MATE 前向保存块状态供 FLA 反向使用。 |
| `bash launch-shared-expert-overlap.sh hostfile` | 让共享专家的计算与路由专家的传输重叠。 |
| `bash launch-retained-gdn-state-shared-expert.sh hostfile` | 组合 GDN 块状态复用和共享专家重叠。 |
| `bash launch-mate-full-serial.sh hostfile` | 在组合配方中用 MATE 执行路由专家的前向、输入梯度和权重梯度。 |
| `bash launch-mate-replay-combine.sh hostfile` | 在 MATE 串行配方的单层重算中跳过仅用于生成层输出的专家合并。真实前向和反传沿用 ACE。 |
| `bash launch-mate-replay-expert-tail.sh hostfile` | 在单层重算中进一步省掉生成临时输出的专家 FC2 前向和反置换，已完成双机 20 步复测。 |
| `bash launch-retain-gdn.sh hostfile` | 使用 BF16 动量，保留 8 个 GDN 子层的激活，已选层的专家 MLP 继续重算。 |
| `bash launch-deepep.sh hostfile` | 使用普通 DeepEP 执行专家传输。 |

ACE 重叠配方在长程验证中遇到 GPU 执行超时。跳过重算专家合并的串行配方已通过 100 步复测，可用 `bash launch-mate-replay-combine.sh --steps 100 hostfile` 复跑。

Q/K、MATE、专家重排和 GDN 反向调优的入口要求训练框架目录中的 `ms-swift` 含本分支 `swift/model/models/qwen.py` 的 packed Q/K 改动。准备独立的测试框架目录并保留镜像所用的历史 MUSA 适配，再把 hostfile 中的 `QWEN36_MEGATRON_STACK` 指向这个目录。运行 `--dry-run` 可核对配方，正式启动会检查两个节点上的 Swift 源码。专家重排入口每次从原始模型权重开始。

## 查看进度和排查

在控制端保持启动会话，例如在 `tmux` 中执行较长的训练。若需要覆盖 worker 的超时预算，在 hostfile 增加 `# env BENCHMARK_TIMEOUT_SECONDS=7200`，单位为秒。100 步默认采用该超时。

在可读共享盘的机器或训练 Pod 上，打开控制端打印的 `run_dir`。训练进度见 `train.node*.log`，结束后核对两个 `launcher.node*.exit` 都为 0，再看 `summary.json` 的步数和计量窗口。控制端的 `client_logs` 内还有各节点的连接与拉起日志。这些入口的 checkpoint 保存均关闭。

需要定位单步算子时，可单独开启 Trace。以下示例在第 3 步采集，并在 `run_dir` 写出 `step3.rank*.json.gz`。

```bash
bash launch.sh --steps 5 --profile-step 3 hostfile
bash launch-mate-packed-fa3-native-ce-stats.sh --steps 7 --profile-step 5 --profile-ranks 0,8 hostfile
```

第二条命令采两节点各一个 rank 的第 5 步 Trace，同时校验两个节点都正常退出。Trace 运行以指定的 `step*.rank*.json.gz` 文件为结果。统计训练吞吐时单独运行不开 profiler 的配方。
