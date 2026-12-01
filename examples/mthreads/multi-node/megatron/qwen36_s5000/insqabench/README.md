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

复制 `hosts.2node.example` 为 `hostfile`，填写集群命名空间、Deployment、共享路径、模型和依赖路径。用 `kubectl -n <namespace> get pods -o wide` 核对两个 Pod 的实际地址和名称，按 `IPv4 slots=8 # pod=NAME` 填写，第一行是 rendezvous 节点。镜像 digest 取自两个 Pod 的 `main` 容器 `status.containerStatuses[].imageID`。所有设置都填字面量，保留 `# env` 前缀。变量优先级为命令行、已导出的环境变量、hostfile。

```bash
cp -n hosts.2node.example hostfile
# 填写 hostfile 后在 kubectl 控制端运行
bash launch.sh --dry-run hostfile
bash launch.sh hostfile
```

模板复跑 10.265% MFU 的 20 步配置，最紧卡驱动峰值 74.75 GiB。使用原生 ACE、TP1/PP1/CP1/EP8、MBS1/GBS128、packed KKT、BF16 主梯度和 MATE 专家权重梯度。重算前 39 层，词表头按 4,096 个监督位置重算。ACE 每个 EP 组使用一个 16,384-token 缓冲，`QWEN36_SWIFT_DEPS` 填 qwen-vl-utils 路径即可。训练 worker 设置 `PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`，用于缓解显存碎片，实际值记录在 `source.node*.log`。

启动后看控制端打印的 `run_dir`。复核 `train.node*.log`、`launcher.node*.exit` 和 `summary.json`。两个节点均退出 0 且汇总通过时，控制端退出 0。验收配方关闭 checkpoint 保存，`summary.json` 记录逐 rank 的 ACE 派发和合并、训练 loss 与 grad norm、有效和监督 token 吞吐，以及 PyTorch 峰值分配和保留显存。

## 已验证的性能与优化

MFU 按有效输入和原始注意力段长度估算模型 FLOPs，分母为每卡 500 BF16 稠密 TFLOP/s。性能窗口关闭 profiler，20 步使用第 11–20 步。驱动显存值来自训练期间对最紧卡的采样。

| 已跑完的配置 | 步数与计量窗口 | 秒/步 | 有效 token/s | MFU | 驱动峰值 |
| --- | --- | ---: | ---: | ---: | ---: |
| PP4/EP4，ACE，GBS64 | 20 步，第 11–20 步 | 34.26 | 30,496 | 6.86% | 72.72 GiB |
| PP4/EP4，ACE 加 packed KKT，GBS64 | 20 步，第 11–20 步 | 31.72 | 32,941 | 7.41% | 72.51 GiB |
| PP4/EP4，ACE，GBS128 | 8 步，第 3–8 步 | 63.51 | 32,900 | 7.40% | 72.59 GiB |
| PP4/EP4，ACE 加 packed KKT，10/10/10/10，GBS128 | 20 步，第 11–20 步 | 58.82 | 35,529 | 7.991% | 72.85 GiB |
| PP4/EP4，ACE 加 packed KKT，10/11/11/8，GBS128 | 20 步，第 11–20 步 | 55.92 | 37,372 | **8.406%** | 65.92 GiB |
| PP1/EP8，ACE，GBS64，BF16 主梯度，分块词表 CE | 5 步，第 3–5 步 | 27.68 | 37,742 | 8.49% | 79.83 GiB |
| PP1/EP8，ACE 加 packed KKT，GBS128，BF16 主梯度，分段词表头，合并参数聚合 | 20 步，第 11–20 步 | 48.47 | 43,114 | **9.697%** | 74.64 GiB |
| PP1/EP8，同配方重算前 39 层 | 20 步，第 11–20 步 | 47.93 | 43,597 | 9.806% | 75.20 GiB |
| PP1/EP8，保留三层全注意力激活，2,048 词表头分块，MATE 专家权重梯度 | 20 步，第 11–20 步 | 47.52 | 43,976 | 9.891% | 79.73 GiB |
| PP1/EP8，同配方加 MUSA 路由前缀和 | 20 步，第 11–20 步 | 45.52 | 45,906 | **10.325%** | 79.83 GiB |
| PP1/EP8，重算前 39 层、MATE 专家权重梯度、MUSA 路由前缀和（模板） | 20 步，第 11–20 步 | 45.78 | 45,641 | **10.265%** | 74.75 GiB |

- **DeepEP ACE。** `megatron_ace_capacity.py` 在首次创建缓冲前统一各 rank 的容量。GBS64 的 20 步验收中，16 个 rank 合计完成 153,600 次 dispatch 和同样多的 combine。
- **监督位置词表投影与分块 CE。** `megatron_sparse_sft_head.py` 只投影监督位置。可选 `QWEN36_TILED_VOCAB_CE=1` 使用 `megatron_tiled_vocab_cross_entropy.py`，按块用 FP32 做 logsumexp，反向按块写 BF16 梯度，避免整块 FP32 logits。真实词表大小、12,000 个监督位置的算子对照中，loss 最大绝对差为 `1.91e-6`，额外分配峰值从 22.20 GiB 降到 5.55 GiB。PP1 的 16 个 rank 共命中分块 CE 320 次。
- **分段重算词表头。** `QWEN36_HEAD_RECOMPUTE_ROWS=4096` 按监督位置切块，反向逐块重算词表投影和 CE。实际词表大小的单卡对照中，整块和分段投影的额外显存峰值分别为 11.10 与 4.77 GiB，抽样权重梯度的相对 L2 误差 0.176%。完整 20 步中，16 rank 合计 2,560 次调用均命中该路径。
- **FLA packed KKT。** `benchmark_fla.py` 在 packed BF16 输入上用分离 KKT 路径处理原始段边界。真实 16K GDN 输入的前反向耗时从 88.64 ms 降到 80.05 ms，最大梯度相对 L2 误差 0.206%。加入原生 ACE GBS64 配方后，20 步对照吞吐提高 8.02%，20 步最大 loss 绝对差 0.000797。用 hostfile 的 `# env QWEN36_FLA_PACKED_KKT=1` 启用。[FLA 官方 GDN 实现](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py)
- **专家重排前缀和。** `scripts/megatron_te_permutation_prefix.py` 接到镜像 BF16 路径使用的 `make_row_id_map_musa`。对每个 block 先求一次计数前缀和，再写出两种布局的行号表。16 个 rank 首次调用都校验两张表逐元素相同。与相同节点、相同参数的 9.891% 组相比，20 步吞吐提高 4.39%，320 条逐步数据计数及 16 个首批指纹一致，最大 loss 差 0.001203。
- **流水线切层。** `prepare_insqa_megatron.py` 将末段的两层分别移到中间两段。与同样 GBS128、相同 20 步日程的 10/10/10/10 配方相比，吞吐提高 5.19%，最紧卡峰值减少 6.93 GiB。320 条逐 rank 步记录及四个首批次指纹一致，最大 loss 绝对差 0.000349。

模板通过 `# env QWEN36_STAGE_RECOMPUTE_LAYERS=39` 保留最后一层前向激活。该拓扑加入 MATE 和新的路由前缀和后，两组节点均有达到 10% 的配方，模板保留约 5.25 GiB 的显存余量。

复跑 10.325% 的性能配方时，复制 PP1 模板，移除 `QWEN36_STAGE_RECOMPUTE_LAYERS` 行，并按下列值填写。20 步内 16 个 rank 各命中 FC1 和 FC2 权重梯度直写 6,400 次。在相同样本计数和优化日程的双机对照中，MATE 配方的吞吐比 TE 高 1.84%，最大 loss 绝对差为 0.000999。加入 MUSA 路由前缀和后，该组最紧卡余量约 0.17 GiB。[MATE GEMM 文档](https://mate-docs.mthreads.com/latest/api/gemm.html)

```text
# env QWEN36_HEAD_RECOMPUTE_ROWS=2048
# env QWEN36_SAVE_ACTIVATION_LAYERS=32,36,40
# env QWEN36_MATE_WGRAD=direct
```

复跑显存余量较大的 8.406% 配置时，复制模板并移除 `QWEN36_STAGE_RECOMPUTE_LAYERS` 和 `QWEN36_MATE_WGRAD` 两行，按下面的值修改对应设置，然后运行 `bash launch.sh hostfile`。

```text
# env QWEN36_SFT_PROFILE=pp4ep4-tail8
# env QWEN36_MAIN_GRADS_DTYPE=fp32
# env QWEN36_TILED_VOCAB_CE=0
# env QWEN36_HEAD_RECOMPUTE_ROWS=0
# env QWEN36_SINGLE_PARAM_GATHER=0
```

`--steps N` 和 `--global-batch N` 可覆盖步数和批量。也可通过 `QWEN36_TRAIN_STEPS` 和 `QWEN36_GLOBAL_BATCH` 写入 hostfile。使用 `--profile-step 5` 采集单步 Trace，按流水段写出 `step5.rank*.json.gz`，采集时另用一轮关闭 profiler 的运行计算 MFU。
