# Qwen3-Omni S5000: BF16 throughput recipe

## Qwen3-Omni-30B-A3B · 双机 16 卡 S5000 · BF16 吞吐实验

新增独立目录 `examples/mthreads/multi-node/megatron/qwen3_omni_30b_a3b/mfu35`。沿用目标分支的百步配方作为回退入口，不覆盖其 WORLD P2P 实现。与 #8 的 INT8/INT4 通信实验不同，本配方的专家激活、输出和梯度均通过 BF16 传输。需要预置训练镜像、模型和输入，适用于指定拓扑与固定形状。

|运行|第 6–10 步均值|逐步最慢卡均值|MFU|packed token/s|
|---|---:|---:|---:|---:|
|sz36ab48 BF16 对照|46.64941 s|46.65024 s|34.3862%|89,911|
|sz36ab66 归约校准后|45.67997 s|45.68102 s|35.1160%|91,819|
|sz36ab67 Git 导出复跑|45.72167 s|45.72286 s|35.0839%|91,736|

关闭 profiler，语言和音频参与训练，视觉塔和 aligner 冻结。全局 batch 512、微批 2、序列 8192，PP2（18/30）、TP1、EP4、DP8。以上为固定重复音频的十步吞吐实验。以 rank 0 第 6–10 步平均秒数 s 计算 `MFU% = 512 × 250.64 / (16 × 500 × s) × 100`，吞吐为 `4194304 / s`。两个新版本都完成十步，双端退出 0，无显存分配重试或 OOM。其他输入分布仍可能超出显存。

## 独立语音检查与限制

质量实验 sz36ab65 单独使用 GBS 16、十步训练，启用梯度采集和存盘，不参与上表计时。LibriSpeech train-clean-5 的 1502 条语音拼为 38 条训练序列，有重复使用。16 卡输入哈希与对照一致。首步 loss 0.21026，末两步均值 0.014774；对 sz36ab14 的 31,180,574,080 个梯度元素，余弦 0.999970，相对 L2 0.007756。质量实验使用格式化前的校准实现，Git 导出包复测的是吞吐。

在 dev-clean 的 40 人、200 句、4012 词上，贪心识别 WER 为 1.2712%（51 次编辑），参考文本 NLL 为 0.515348。相对原始 BF16 对照 ab12，WER +0.0499 个百分点，NLL +0.26%；相对近期 BF16 对照 ab45、ab54，WER 分别 +0.0748、+0.0499 个百分点，NLL 分别 +1.48%、+5.92%，均超出预设的 1% 观察线。对照自身也有波动；仅一轮候选和小样本英语 ASR，不能据此断言训练质量等价或长期收敛。此 PR 仅作为吞吐实验供评审。

See [performance notes](PERFORMANCE.md) and [measurements](benchmarks.json).

You need the prepared MUSA training-suite image, the model shards, and a fixture directory containing `train.jsonl` and `manifest.json`. Install the audio Python dependencies in the image or set `AUDIO_DEPS_DIR` to an absolute directory containing those dependency packages. Stage the same checkout on both hosts. Each container reads a shared work directory and mounts its inputs read-only.

## Start a run

Set `WORK`, `MODEL_DIR`, `DATA_DIR`, `MASTER_ADDR`, and `IMAGE` on both hosts. Set `IMAGE` to the prepared image's local digest reference. The measured image was training-suite v2.2.2, digest `sha256:b91601ac87255e93bd97f2f7593c91fa65fcf8a7cd360cbe70028a2cb3694a45`.

Before launching, export `PROFILE=0`, `STEPS=10` and `QWEN_ROCE_RAILS` as described below. Use the same `TRIAL` on both hosts. Start rank 1 and then rank 0. The following commands run on the corresponding hosts.

```bash
TRIAL=omni-bf16-35 NODE_RANK=1 bash run_node.sh
TRIAL=omni-bf16-35 NODE_RANK=0 bash run_node.sh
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

Use the prepared 192-row repeated-audio fixture. A different fixture can change routing, memory, and timing. Check `metrics_steps.jsonl` and all 16 `metrics_rank*.json` under the trial directory. Inspect `RING128`, `INTER127`, `DUAL125`, `SOURCE90` and `SYNC75` in both logs. Each rank should report 5,760 (first stage) or 9,600 (second stage) fast attention calls across ten steps. Keep Python assertions enabled. This code relies on the pinned versions of private Megatron, TE and MUSA APIs; it is not a drop-in switch for arbitrary batch sizes or model variants.

## Local checks

```bash
bash -n run_node.sh
bash -n launch.sh
bash -n scripts/run_train_megatron.sh
python -B -m unittest discover -s tests -v
```

The local tests substitute Docker, device discovery, and torchrun. They verify the host/container argument contract, rank agreement, source staging, and safeguards for occupied resources.
