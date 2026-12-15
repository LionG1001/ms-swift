# Qwen3-Omni S5000: experimental throughput recipe

## 双机 16 卡 S5000：Qwen3-Omni-30B-A3B 训练吞吐实验

独立目录 `examples/mthreads/multi-node/megatron/qwen3_omni_s5000/mfu36`，保留现有百步配方和 WORLD P2P 路径。新目录沿用 R74 的八路 RoCE，优化专家路由、注意力、音频前端和优化器状态搬运。回退时直接使用原 `mfu` 目录。

**一次超过 36%，交付复跑未稳定超过。** 语言和音频 BF16 训练，视觉与 aligner 冻结。专家隐藏态前向 INT8、反向 INT4（有损），不是纯 BF16 成绩。最终两轮反向抽样相对 L2 最大约 10.34%。独立纯 BF16 对照 w05 为 50.95677 秒、31.47955%，使用较早计算路径，不是对最终分支只切换通信精度。固定重复音频样本仅测吞吐，十步不验证收敛或训练质量。

|运行|第 6–10 步均值|逐步取 16 卡最慢后均值|MFU|packed token/s|首末 loss|
|---|---:|---:|---:|---:|---|
|sz36aa08 原始达标快照|44.53968 s|44.54105 s|36.0150%|94,170|0.436384 → 0.014170|
|sz36aa09 格式化后 Git 导出包|44.83668 s|44.83790 s|35.7764%|93,546|0.436384 → 0.013196|

两轮均关闭 profiler，完成十步，梯度有限、双端退出 0。首轮未发生分配重试；复测 rank 4 有 24 次显存分配重试，第十步 45.559 秒，保留该步。首段采样峰值达 81,804 / 81,920 MiB，其他输入可能 OOM。Git 包复测的 28 个脚本和依赖与实际运行归档逐字节一致。Linux 启动测试 5/5 通过；Windows 上依赖 Bash 的测试未通过，复现请用 Linux。

## 计量与核验

全局 batch 512，微批 2，序列 8192，PP2（18/30）、EP4、DP8、TP1。以主记录第 6–10 步平均秒数 `s` 计算：`MFU% = 512 × 250.64 / (16 × 500 × s) × 100`；`packed token/s = 4194304 / s`。每卡峰值固定 500 TFLOP/s。每个实验只取一个完整窗口，不按最快步筛选。

See [the performance index](PERFORMANCE.md) and [five-step samples](benchmarks.json). This is a fixed-shape throughput benchmark, not a general training configuration. Its expert transport is lossy. Do not use these results as a convergence claim. Checkpoint saves and evaluation are disabled.

You need the prepared MUSA training-suite image, the model shards, and a fixture directory containing `train.jsonl` and `manifest.json`. Install the audio Python dependencies in the image or set `AUDIO_DEPS_DIR` to an absolute directory containing those dependency packages. Stage the same checkout on both hosts. Each container reads a shared work directory and mounts its inputs read-only.

## Start a run

Set `WORK`, `MODEL_DIR`, `DATA_DIR`, `MASTER_ADDR`, and `IMAGE` on both hosts. Set `IMAGE` to the prepared image's local digest reference. The measured image was training-suite v2.2.2, digest `sha256:b91601ac87255e93bd97f2f7593c91fa65fcf8a7cd360cbe70028a2cb3694a45`.

Before launching, export `PROFILE=0`, `STEPS=10` and `QWEN_ROCE_RAILS` as described below. Use the same `TRIAL` on both hosts. Start rank 1 and then rank 0. The following commands run on the corresponding hosts.

```bash
TRIAL=omni-mfu36 NODE_RANK=1 bash run_node.sh
TRIAL=omni-mfu36 NODE_RANK=0 bash run_node.sh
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

Use the prepared 192-row repeated-audio fixture. A different fixture can change routing, memory, and timing. Check `metrics_steps.jsonl` and all 16 `metrics_rank*.json` under the trial directory. Inspect `VIEW44`, `JOIN36`, `BPACK36`, `JUMP46`, `ONCE42`, `PRE43` and `OUT43` in both logs. Each rank should report 5,760 (first stage) or 9,600 (second stage) fast attention calls across ten steps. Keep Python assertions enabled. This code relies on the pinned versions of private Megatron, TE and MUSA APIs; it is not a drop-in switch for arbitrary batch sizes or model variants.

## Local checks

```bash
bash -n run_node.sh
bash -n launch.sh
bash -n scripts/run_train_megatron.sh
python -B -m unittest discover -s tests -v
```

The local tests substitute Docker, device discovery, and torchrun. They verify the host/container argument contract, rank agreement, source staging, and safeguards for occupied resources.
