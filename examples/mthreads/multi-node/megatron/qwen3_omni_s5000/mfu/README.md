# Qwen3-Omni-30B-A3B on two S5000 nodes

This example reproduces the R74 benchmark configuration. It trains the language and audio parameters in BF16, with the vision tower and aligner frozen. The workload uses an 8192-token prepared fixture, global batch size 512, microbatch size 2, two pipeline stages with 18 and 30 decoder layers, and EP4.

You need the prepared MUSA training-suite image, the model shards, and a fixture directory containing `train.jsonl` and `manifest.json`. Install the audio Python dependencies in the image or set `AUDIO_DEPS_DIR` to an absolute directory containing those dependency packages. Stage the same checkout on both hosts. Each container reads a shared work directory and mounts its inputs read-only.

## Start a run

Set `WORK`, `MODEL_DIR`, `DATA_DIR`, `MASTER_ADDR`, and `IMAGE` on both hosts. Set `IMAGE` to the prepared image's local digest reference. The recorded R74 image was training-suite v2.2.2, digest `sha256:b91601ac87255e93bd97f2f7593c91fa65fcf8a7cd360cbe70028a2cb3694a45`.

Use the same `TRIAL` on both hosts. Start rank 1 and then rank 0. The following commands run on the corresponding hosts.

```bash
TRIAL=omni-r74 NODE_RANK=1 bash run_node.sh
TRIAL=omni-r74 NODE_RANK=0 bash run_node.sh
```

Set `QWEN_ROCE_RAILS` on both hosts to eight local `hca@interface` pairs in GPU index order for the measured transport. The launcher uses the TCP pipeline transport when this variable is empty. Set `QWEN_TCP_IFNAME` for the TCP transport and `MCCL_SOCKET_IFNAME` for the training process group. `PORT` selects the rendezvous port. Use `STEPS` and `RUN_TIMEOUT_SECONDS` for longer stability runs.

Rank 0 stages the scripts, dependency adapters, input hashes, and effective settings under `WORK/trials/TRIAL`. Rank 1 verifies the settings and the staged files before training. The launcher refuses a reused trial name, busy devices, and occupied rendezvous or pipeline ports. Keep the benchmark's run directory to preserve its logs and metrics.

## Read the results

Use the mean duration of steps 6–10 with `PROFILE=0` for short runs. Compare runs with the same `DEVICE_TFLOPS` reference. Its default is in `configs/recipe.sh`. Calculate throughput from the total packed tokens divided by the total duration in the comparison window. Use a separate run with `PROFILE=1` to collect a Trace.

Use the generated metrics under `WORK/trials/TRIAL/project/results/` for step times and MFU. This benchmark skips checkpoint saves and evaluation.

## Local checks

```bash
bash -n run_node.sh
bash -n launch.sh
bash -n scripts/run_train_megatron.sh
python -B -m unittest discover -s tests -v
```

The local tests substitute Docker, device discovery, and torchrun. They verify the host/container argument contract, rank agreement, source staging, and safeguards for occupied resources.

## 中文使用说明

双机各用 8 张 S5000，先在两端准备同一代码版本、固定镜像、模型和 8192 token 数据。设置共享 `WORK`，指定 `MODEL_DIR`、`DATA_DIR`、`MASTER_ADDR`、`IMAGE` 和同名 `TRIAL`。先启动 rank 1，再启动 rank 0。实测 RoCE 配方需提供按本机 GPU 顺序排列的 8 对 `QWEN_ROCE_RAILS`。留空时走 TCP，相关网络接口由本机环境设置。关闭 profiler 后使用相同的统计窗口和 `DEVICE_TFLOPS` 口径，默认值见 `configs/recipe.sh`。步时和 MFU 读本次生成的 `WORK/trials/TRIAL/project/results/`。
