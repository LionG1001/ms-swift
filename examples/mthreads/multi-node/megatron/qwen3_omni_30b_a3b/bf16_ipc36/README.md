# Qwen3-Omni-30B-A3B · BF16 IPC

## 双机 16 卡 S5000：联合平衡 FC1 / FC2 专家权重梯度

当前目录使用 [ab80 专家顺序](JOINT_PLACEMENT.md)，单次十步训练稳态 **44.38006 s/步，94,509 packed token/s**。以单卡 500 TFLOP/s 折算，Omni MFU 为 **36.14%**，Megatron 标准 Transformer 公式为 **32.89%**。下表和原型精度结果为调整顺序前的历史记录。请从逻辑专家编号的 HF 权重启动，不要跨顺序直接续载物理分片或优化器状态。

## 历史基线：BF16 MoE 分发与专家重排融合

在同机八卡间用 MUSA IPC 发布 BF16 源行，Triton 按路由直接写入专家输入布局。前向激活和反向梯度共用读取逻辑，保留两路校准 BF16 归约。与 #13 相比，运行脚本的变化集中在分发和训练结束回调；不依赖 #13 合入。独立目录 `examples/mthreads/multi-node/megatron/qwen3_omni_30b_a3b/bf16_ipc36`，父目录的百步配方不变。

|版本|第 6–10 步均值|逐步最慢卡均值|MFU|packed token/s|
|---|---:|---:|---:|---:|
|ab66 原 BF16 交换|45.67997 s|45.68102 s|35.1160%|91,819|
|ab68 IPC 原型|44.47050 s|44.47191 s|36.0710%|94,317|
|ab69 原型复跑|44.50936 s|44.51039 s|36.0395%|94,234|
|ab72 Git 导出 81862d9|44.45839 s|44.45950 s|36.0808%|94,342|

语言和音频参与训练，视觉和 aligner 冻结。每轮关闭 profiler，固定 192 条重复音频，GBS 512、微批 2、序列 8192、PP2（18/30）、EP4、DP8、TP1。按 rank 0 第 6–10 步平均秒数 s 计算 `MFU% = 512 × 250.64 / (16 × 500 × s) × 100`，`packed token/s = 4194304 / s`。每卡分母 500 TFLOP/s。未筛选最快步。

Git 导出包双端退出 0，28 个运行文件逐字节一致；16 卡全部正常关闭 IPC，首微批 768 次分发对照通过，零分配重试、零 OOM。Linux 启动契约测试 5/5。关闭改由全部 rank 的训练结束回调触发，仅验证十步正常结束。要求同机 DP8 的七个对端都可访问，保持断言开启。

另行用原型进行十步真实语音检查，首步全局梯度余弦 0.999969，dev-clean 200 句 WER 1.2213%。相对两次近期 BF16 对照，参考文本 NLL +1.37% / +5.81%，超出 1% 观察线；相对 #13 对应的原型为 −0.11%。未验证长训质量。回退时直接使用父目录原配方。

[原理、时序和验证边界](PERFORMANCE.md) · [逐步数据](benchmarks.json)

You need the prepared MUSA training-suite image, the model shards, and a fixture directory containing `train.jsonl` and `manifest.json`. Install the audio Python dependencies in the image or set `AUDIO_DEPS_DIR` to an absolute directory containing those dependency packages. Stage the same checkout on both hosts. Each container reads a shared work directory and mounts its inputs read-only.

## Start a run

Set `WORK`, `MODEL_DIR`, `DATA_DIR`, `MASTER_ADDR`, and `IMAGE` on both hosts. Set `IMAGE` to the prepared image's local digest reference. The local Docker image ID recorded for ab72 was `sha256:eeb71d098b814c3ec15357075269c2087bb0b3cbe3eae20eea7ab271497aeaf8`. This is not a registry pull URL.

Before launching, export `PROFILE=0`, `STEPS=10` and `QWEN_ROCE_RAILS` as described below. Use the same `TRIAL` on both hosts. Start rank 1 and then rank 0. The following commands run on the corresponding hosts.

```bash
TRIAL=omni-ipc36 NODE_RANK=1 bash run_node.sh
TRIAL=omni-ipc36 NODE_RANK=0 bash run_node.sh
```

Set `QWEN_ROCE_RAILS` on both hosts to eight local `hca@interface` pairs in GPU index order for the measured transport. The launcher uses the TCP pipeline transport when this variable is empty. Set `QWEN_TCP_IFNAME` for the TCP transport and `MCCL_SOCKET_IFNAME` for the training process group. `PORT` selects the rendezvous port. Use `STEPS` and `RUN_TIMEOUT_SECONDS` for longer stability runs.

Rank 0 stages the scripts, dependency adapters, input hashes, and effective settings under `WORK/trials/TRIAL`. Rank 1 verifies the settings and the staged files before training. The launcher refuses a reused trial name, busy devices, and occupied rendezvous or pipeline ports. Keep the benchmark's run directory to preserve its logs and metrics.

## Read the results

The primary benchmark is the mean duration of steps 6–10 with `PROFILE=0`. Use the fixed per-card denominator of 500 TFLOP/s for comparisons on these hosts. Calculate throughput from the total packed tokens divided by the total duration in the same window. Set `PROFILE=1` to collect a Trace separately.

Expected SHA-256 fingerprints in `trial.env` for the archived run:

```text
model_index_sha256=03ffe9a54efe9007ceb788c2b036f5c589094918c4582add4e92bc17e1cba838
fixture_manifest_sha256=b5d08d3956d249d28bcf7c41604ae7ccbd9b340a6c6394ef427f3c5604d3f89c
fixture_rows_sha256=05e6ad84167607a94792fe65f75bb9fcac438ca0aa4d2aad1162ddf27b4e8184
```

Use the prepared 192-row repeated-audio fixture. A different fixture can change routing, memory, and timing. Check `metrics_steps.jsonl` and all 16 `metrics_rank*.json` under the trial directory. Inspect `IPC129`, `RING128`, `INTER127`, `DUAL125`, `SOURCE90` and `SYNC75` in both logs. Each rank should report 5,760 (first stage) or 9,600 (second stage) fast attention calls across ten steps. Keep Python assertions enabled. This code relies on the pinned versions of private Megatron, TE and MUSA APIs; it is not a drop-in switch for arbitrary batch sizes or model variants.

## Local checks

```bash
bash -n run_node.sh
bash -n launch.sh
bash -n scripts/run_train_megatron.sh
python -B -m unittest discover -s tests -v
```

The local tests substitute Docker, device discovery, and torchrun. They verify the host/container argument contract, rank agreement, source staging, and safeguards for occupied resources.
