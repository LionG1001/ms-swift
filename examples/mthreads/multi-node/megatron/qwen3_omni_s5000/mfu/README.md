# Qwen3-Omni-30B-A3B 双机全参 SFT（S5000 MFU 优化配方）

两个节点各 8 卡 S5000 做 BF16 全参 SFT（含音频塔），8192 token 打包（音频 7282 + 文本，监督 907）。交付配置为 **PP2 × EP4 × DP2、18/30 两段都不重算、每卡 64 个 micro-batch、跨节点 TCP 流水线、`seccomp=unconfined`**，实测稳态第 6–10 步 **82.1 s/步（512 条）→ MFU 21.2%**；单机 8 卡配置 **3.46 s/步（8 条）→ 15.7%**。

MFU 口径：`全局 batch × 250.64 TFLOP ÷ (稳态步时 × 卡数 × 460 TFLOP/s)`，稳态取第 6–10 步均值。

## 结果

| 规模 | 配置 | 步时 | MFU |
| --- | --- | ---: | ---: |
| 起点（11/27 基线，12/01 复现） | 单机，全重算 | 4.20 s / 8 条 | 13.0% |
| 单机最佳 | EP4×DP2 + 拷贝引擎同步 | **3.46 s / 8 条** | **15.7%** |
| **双机最佳（本配方）** | PP2×EP4×DP2，m=64，TCP 流水线，seccomp 关 | **82.1 s / 512 条** | **21.2%** |

逐步指标（step 耗时、SM active、DRAM active、MBU、MFU、显存峰值）、逐项优化收益账、否决清单和 kernel 侧剩余空间见 `docs/`。

## 准备环境和数据

- 镜像：验收镜像 `registry.mthreads.com/mcconline/training-suite:v2.2.2`（四季青 `harbor.mthreads.com:4433/his-test/training-suite:v2.2.2`）；本目录的 `Dockerfile` 可在其上加交付层构建可直接启动的镜像（京东规范，见 `docs/IMAGE.md`）。实测环境：MUSA 驱动 3.3.8、torch/torch_musa 2.9.0.post1、ms-swift 4.5.3、Megatron Core 0.19.1、mcore-bridge 1.6.3、TransformerEngine 2.13.0、MCCL 2.11.4。
- 两台 8×MTT S5000 80 GiB，同一网段（流水线 TCP 默认走 `bond0`，用 `TCP_IFNAME`/`MCCL_IFNAME` 改），容器需要 `hostNetwork` 或等价直通。
- 共享盘：两台机同一绝对路径，默认 `/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201`，用 `QWEN_ROOT` 覆盖。其下放模型与数据（见下）。
- 模型：[Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)，目录需含 `model.safetensors.index.json`（示例：`$QWEN_ROOT/models/Qwen3-Omni-30B-A3B-Instruct`）。
- 数据：基准吞吐 fixture 用 `prepare-inputs.sh` 生成（192 行合成样本 + `manifest.json` + `train.jsonl`）；真实数据用 `source/prepare_qwen_data.py` 转换，格式说明见 `docs/GUIDE.md` §4。
- 依赖（**硬性**）：`deps/` 里只有自研模块（`ace_alltoall.py`、`patch_megatron_logits.py`、`flops_mbu.py`）。**`qwen-omni-utils >= 0.0.9`（swift 加载 Qwen3-Omni 必需）及 `librosa`/`audioread`/`pooch` 不在仓库里，必须自行放进 `deps/`**：在有外网且有训练镜像的机器上跑 `bash fetch_deps.sh . && bash trim_deps_in_image.sh .`（第二步不能省：`pip --target` 会把 numpy 等整包拖进来覆盖镜像的栈）。训练脚本启动时检查不到会尝试 `pip install`，**离线集群上会直接失败**（imgtest5 的翻车点）。容器里 `PYTHONPATH` 含 `deps/`。

```bash
export QWEN_ROOT=/workspace/qwen3omni          # 共享盘根目录（两台一致）
export QWEN_MODEL_DIR=$QWEN_ROOT/models/Qwen3-Omni-30B-A3B-Instruct
export QWEN_DATA_DIR=$QWEN_ROOT/fixtures/qwen
bash prepare-inputs.sh                          # 生成 fixture + manifest（已有模型/数据会复用并校验）
```

## 启动

两种方式共用同一套 `source/`、`base/`、`deps/`；方式 A 把文件层打进镜像，宿主机只需一个 `run_node.sh`。

```bash
cp -n hosts.2node.example hosts.env && vi hosts.env     # 填两台机 IP、共享盘、模型路径
```

**方式 A：镜像 + `run_node.sh`（推荐）**

```bash
# 两台机先 pull 同一个镜像；node 1 先起，node 0 几秒后
source hosts.env
IMAGE=<镜像完整地址> MODE=pp NNODE=2 NODE_RANK=1 TRIAL=run_$(date +%m%d_%H%M) bash run_node.sh
# node 0：同一条命令，NODE_RANK=0
```

**方式 B：宿主机直接跑启动器（不需要镜像，容器里用基底镜像）**

```bash
cd <本目录>
export QWEN_SRC=$PWD/source QWEN_BASE=$PWD/base QWEN_DEPS=$PWD/deps
source hosts.env
IN_CONTAINER=0 VARIANT=pp2_best MB_PER_RANK=64 RECOMP=none EP=4 LAYOUT=uneven3 \
ROUTER_DTYPE=bf16 NO_COREATTN_RECOMP=1 TCP_ASYNC=1 SECCOMP=unconfined \
NNODE=2 NODE_RANK=1 TRIAL=run_$(date +%m%d_%H%M) bash source/launch_pp.sh
# node 0：同上，NODE_RANK=0
# 单机：VARIANT=aceparamgrad2 NODE_RANK=0 MASTER_ADDR=127.0.0.1 bash source/launch_remote.sh
```

方式 B 要求宿主机能 `docker run --runtime=mthreads`，容器里用 `IMAGE`（基底镜像或交付的临时镜像）跑训练；`QWEN_ROOT/trials/<TRIAL>` 是 stage 出来的试验现场。

不传 knob 时就是交付配置（`launch.sh` 里写死的默认值）；`configs/best-2node.env`、`configs/best-single.env` 列出了每一项生效值和对应实测结果。`SECCOMP=unconfined` 必须带：内核 5.15 + runc 1.1.x 下默认 seccomp 会在容器内强制打开 Speculative Store Bypass 缓解，步时 +3–4%（详见 `docs/` 第 18 课）。

## 查看进度和排查

- 容器日志：`docker logs qwen-omni-<TRIAL>-n<节点号>`；退出码在 `QWEN_ROOT/trials/<TRIAL>/node<节点号>.exit`。
- 训练日志：`QWEN_ROOT/trials/<TRIAL>/project/logs/*/train.node<节点号>.log`，每步一行 `[s5000_metrics] step=N time=…s SM=… DRAM=… MBU=…% MFU=…% peak=…GiB`。
- 逐卡明细：同目录 `project/results/*/metrics_rank*.json`（`step_time_s`、`sm_active_pct`、`dram_active_pct`、`peak_alloc_gib`、`gmi_used_mib_max`）。
- 套件的 `MFU=` 字段是"每 rank 1 条"的旧算式，m>1 或 PP 时不可比；报告口径以 `batch × 250.64 ÷ (T × cards × 460)` 为准。
- 间歇停滞（约 40 次双机运行里 2 次，某步不动到容器上限）：重起即可，长跑建议外部 watchdog。TCP 建连偶发重试（自动换端口，≤3 min）。
- 取栈不要用 `pkill -SIGUSR1`：faulthandler 与 gmi 采样线程会撞段错误，而且会误伤 torchrun 启动器；只用 `source/dump_stacks.sh`（按 `LOCAL_RANK` 过滤）。

## 文件说明

| 路径 | 内容 |
| --- | --- |
| `Dockerfile`, `launch.sh`, `run_node.sh` | 交付层镜像（基底 v2.2.2 + 本目录文件层）与容器入口 / 宿主机启动脚本 |
| `source/` | 启动器（`launch_pp.sh` 双机、`launch_remote.sh` 单机、`container_sft*.sh`、`start_sft_node.sh`）、全部运行时补丁（`qwen_*.py`）、数据准备、探针（`probe_*.py`）、trace 分析（`trace_*.py`、`pp_stage_wait.py`）、汇总对比（`summarize.py`、`compare_trials.py`）、单元测试（`test_ace_sync.py`） |
| `base/scripts/` | stage 用的基底脚本：`run_train_megatron.sh`（训练命令与全部参数）、`sft_main.py`、`s5000_*_callback.py`（逐步指标采集） |
| `deps/` | 自研 Python 模块（`ace_alltoall.py` 拷贝引擎交换、`patch_megatron_logits.py`、`flops_mbu.py`） |
| `configs/` | 交付配置的生效值（双机 / 单机） |
| `docs/` | 交付报告、临时训练镜像说明、镜像说明、使用 guide、通信方案说明（MCCL→自研 TCP，含示意图）、优化清单、逐条实验记录、分析报告、教案（MD + HTML 幻灯片） |

## 已知边界

- **数值变更**：MoE router/combine 走 bf16（`--moe_router_dtype none`）、Adam 动量 bf16；loss 轨迹与 11/27 基线一致（0.437 → 0.011），**未做长跑收敛对比**。
- **通信传输是自研 TCP 流水线**：MCCL 的 RoCE 在多进程下会崩、Socket 从 MUSA pinned 内存发送只有 11 MB/s；TCP 走 pageable 中转，每跳约 50 ms，不在关键路径上。传输层偶发停滞，重起即可。
- **离 25% 的实测归因（12/04）**：两段计算量已平衡（各约 1.05–1.10 s/微批），剩余差距是稳态 8–10% 的流水线依赖等待 + 尾部 10% 的慢周期（每次 1.0–2.7 s 的纯停顿，合计 5–7 s/步）。数据侧并行度已排除（worker 2→8 反而慢 4%）；虚拟流水线的 hop 细化被我们 TCP 补丁的返回类型挡住（见 `docs/优化实验记录.md` 12/04 一节）。
- **2 机 22% 以上需要 kernel 层改动**：bf16 ReduceScatter 47 GB/s（fp32 版 147）、专家 GEMM 逐专家发射 191 次/层、每层 `tokens_per_expert` D2H 同步；清单与预算见 `docs/MFU优化交付报告.md` §9。
- 4 机（PP4）实测只有 12.8%：3 个段边界的 TCP 传输串行在关键路径上（每跳 128 ms），RoCE 不可用、33.6 的 400 GbE 与其余三台无三层路由。
