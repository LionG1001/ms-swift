# Qwen3.6-35B-A3B 双机 InsQABench 16K SFT

本例在 `training-suite:v2.2.2` 上使用 2 台 8 卡 S5000 做 BF16 SFT。训练语言模型，冻结视觉组件。原始问答打包至 16,384 token，保留各条问答的注意力边界和监督标签。16 卡验收使用镜像自带的 DeepEP ACE。

## 准备环境和权重

在能访问训练集群的控制端准备 `kubectl`。两个 8 卡 Pod 均为 Ready，属于同一 Deployment，训练容器名为 `main`，启用 `hostNetwork`，在同一路径挂载共享盘。启动端需要 Bash 4.3+。两个 Pod 使用同一套已适配的框架，`QWEN36_MEGATRON_STACK` 指向下面四个 Git 目录的共同父目录。

| 目录 | 验收用 commit |
| --- | --- |
| `ms-swift` | `8b090d796712f8f83bfd9d2ce1d187e184e5684f` |
| `Megatron-LM` | `e3e00bcd537ae295269d0cc0f2e3653d22aebb` |
| `mcore-bridge` | `bc58ea9cf9b1dd2314637703973904f359e67c75` |
| `megatron-lm-musa-patch` | `ab211c3c8d9129a61f85168d2ef8c29941a0eb66` |

使用镜像自带的 PyTorch/MUSA、Transformer Engine、FLA、binpacking 和 DeepEP `1.1.0+fcc0467`。在 `QWEN36_SWIFT_DEPS` 填预先准备的 qwen-vl-utils 0.0.14 导入目录。站点启用 `PYTORCH_JIT=0`，兼容 MUSA 适配和 Swift 导入时的 TorchScript。

从本目录执行下列命令。把 `shared_root` 改为实际共享路径，与 hostfile 的 `QWEN36_ROOT` 一致。已有模型可直接校验。缺少模型时先安装 `huggingface_hub` CLI，再下载固定 revision。[模型页面](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

```bash
shared_root=/workspace/qwen36
model_dir="$shared_root/models/Qwen3.6-35B-A3B"
model_checksums="$(realpath ../model-shards.sha256)"
mkdir -p "$shared_root/download" "$shared_root/runs"
# 仅在缺少模型时执行
hf download Qwen/Qwen3.6-35B-A3B \
  --revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7 --local-dir "$model_dir"
(cd "$model_dir" && sha256sum -c "$model_checksums") &&
  printf '0\n' > "$shared_root/download/verify.exit"
```

## 准备原始 InsQABench

训练使用固定版的 `commonsense_train.json`，共 8,922 条。已有共享文件时直接复用，可用 hostfile 的 `INSQABENCH_TRAIN_FILE` 指向该文件。文件缺失时从可写共享盘的位置下载一次。如果使用镜像源，先设置 `HF_ENDPOINT=https://hf-mirror.com`。[InsQABench 数据集](https://huggingface.co/datasets/JaneDing2025/InsQABench)

```bash
dataset_dir="$shared_root/data/InsQABench.5feac38b"
mkdir -p "$dataset_dir"
hf download JaneDing2025/InsQABench commonsense_train.json --repo-type dataset \
  --revision 5feac38b5e8fe2dec3a5deb5ffe7b7a26578018c --local-dir "$dataset_dir"
printf '25e585d781fc625dfe1b17365613c846ad0506d2491e5c1e00d897c273b64ef2  %s\n' \
  "$dataset_dir/commonsense_train.json" | sha256sum -c
```

启动器按原始顺序把每条记录的 `system`、`instruction` 和 `output` 转成 Swift `messages`。两个 Pod 分别校验原始文件和转换结果，Swift 在训练进程内打包。运行目录记录 `messages.jsonl` 和 `data-manifest.json`。

## 用 hostfile 启动

从本示例目录复制 `hosts.2node.example` 为 `hostfile`。填写实际命名空间、Deployment、共享盘、模型、框架和依赖路径。用 `kubectl -n <namespace> get pods -o wide` 核对两个 Ready Pod 的 IP 和名称。节点行使用 `IPv4 slots=8 # pod=NAME`，第一行是 rendezvous 节点。需要使用其他网卡或端口时，在文件里增加对应的 `MCCL_SOCKET_IFNAME` 或 `MASTER_PORT`。保留 `# env KEY=value` 格式，路径填写绝对路径。

```bash
cp -n hosts.2node.example hostfile
# 填好 hostfile 后执行
bash launch.sh --dry-run hostfile
bash launch.sh hostfile
```

推荐入口默认运行 20 步，使用 PP1/EP8、MBS1/GBS128 和 DeepEP ACE。按同一份 hostfile 运行 100 步时，使用保留部分全注意力层激活的长跑入口。

```bash
bash launch-long.sh hostfile
```

启动后看控制端打印的 `run_dir`。用 `train.node*.log` 查看进度，用 `launcher.node*.exit` 和 `summary.json` 核对训练步数及两端退出状态。两套入口的 checkpoint 保存均关闭。
