# Qwen3.6-35B-A3B 双机 InsQABench 16K SFT

本例使用两台各 8 卡的 S5000 做 BF16 SFT，训练语言模型并冻结视觉组件。输入使用 InsQABench commonsense 训练集，打包至 16,384 token，保留原始问答边界和监督标签。

## 准备环境和数据

在能够访问集群的控制端准备 Bash 4.3+ 和 kubectl。两个训练 Pod 应为 Ready，属于同一 Deployment，容器名为 `main`，启用 `hostNetwork` 并在同一路径挂载共享盘。

使用验收镜像 `harbor.mthreads.com:4433/his-test/training-suite:v2.2.2`。`QWEN36_MEGATRON_STACK` 指向交付环境中的 `ms-swift`、`Megatron-LM`、`mcore-bridge`、`megatron-lm-musa-patch` 四个目录的共同父目录。将 `QWEN36_SWIFT_DEPS` 指向两端可导入的 qwen-vl-utils 0.0.14 目录。

在本示例目录运行准备脚本。把路径改为实际共享根目录，并与 hostfile 中的 `QWEN36_ROOT` 一致。脚本会复用已有模型和数据，缺少时下载固定版本，并检查文件。使用其他模型目录时，可将其作为第二个参数传入，与 `QWEN36_MODEL_DIR` 一致。 [模型来源](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [数据集](https://huggingface.co/datasets/JaneDing2025/InsQABench)

```bash
bash prepare-inputs.sh /workspace/qwen36
```

下载需要 Hugging Face CLI 和共享目录写权限。启动时自动把原始 JSON 转成 Swift 消息，并生成 `messages.jsonl` 与 `data-manifest.json`。Swift 在训练进程内完成编码与打包。

## 用 hostfile 启动

复制 `hosts.2node.example` 为 `hostfile`。填写命名空间、Deployment、共享盘、模型、框架和依赖路径。用 `kubectl -n <namespace> get pods -o wide` 核对两个 Ready Pod 的 IP 和名称，替换模板最后两行，第一行是 rendezvous 节点。换用其他网卡或端口时，可在 hostfile 增加对应设置。

| 配方 | 启动脚本 |
| --- | --- |
| 默认推荐 PP1/EP8，重算前 39 层 | `launch.sh` |
| PP1/EP8，保留第 32、36、40 层全注意力激活 | `launch-retained-activations.sh` |
| PP4/EP4，按 10/11/11/8 切分解码层 | `launch-pp4-ep4.sh` |

三个入口共用同一份 hostfile，默认都是 20 步。用 `--steps N` 修改训练步数，用 `--dry-run` 查看生效配置。

```bash
bash launch.sh hostfile
bash launch-retained-activations.sh --steps 100 hostfile
bash launch-pp4-ep4.sh hostfile
```

启动后，在控制端打印的 `run_dir` 查看 `train.node*.log`、`launcher.node*.exit` 和 `summary.json`。三个入口的 checkpoint 保存均关闭。
