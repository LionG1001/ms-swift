# Qwen3-Omni-30B-A3B on two S5000 nodes

This example reproduces the R74 benchmark configuration. It trains the language and audio parameters in BF16, with the vision tower and aligner frozen. The workload uses an 8192-token prepared fixture, global batch size 512, microbatch size 2, two pipeline stages with 18 and 30 decoder layers, and EP4.

You need the prepared MUSA training-suite image, the model shards, and a fixture directory containing `train.jsonl` and `manifest.json`. Install the audio Python dependencies in the image or set `AUDIO_DEPS_DIR` to an absolute directory containing those dependency packages. Stage the same checkout on both hosts. Each container reads a shared work directory and mounts its inputs read-only.

## Start a run

Set `WORK`, `MODEL_DIR`, `DATA_DIR`, `MASTER_ADDR`, and `IMAGE` on both hosts. Set `IMAGE` to the prepared image's local digest reference. The recorded R74 image was training-suite v2.2.2, digest `sha256:b91601ac87255e93bd97f2f7593c91fa65fcf8a7cd360cbe70028a2cb3694a45`.

Set `QWEN_ROCE_RAILS` on each host to its eight local `hca@interface` pairs in GPU index order. The launcher requires this mapping and access to the RDMA devices. Use the same `TRIAL` on both hosts. Start rank 1 and then rank 0.

```bash
TRIAL=omni-r74 NODE_RANK=1 bash run_node.sh
TRIAL=omni-r74 NODE_RANK=0 bash run_node.sh
```

The archived R74 run used the following mapping on both hosts. Use it if it matches the local GPU and RDMA topology.

```bash
export QWEN_ROCE_RAILS=mlx5_2@ens3np0,mlx5_3@ens4np0,mlx5_4@ens1np0,mlx5_5@ens2np0,mlx5_6@ens7np0,mlx5_9@ens8np0,mlx5_10@ens5np0,mlx5_11@ens6np0
```

Each GPU pair uses a separate two-rank MCCL RoCE communicator for batched PP activations and gradients. The workers use the interface from each rail for TCP bootstrap, as in R74. On hosts where the rail IPs cannot reach each other, set `QWEN_ROCE_BOOTSTRAP_IFNAME` to a reachable interface such as `bond0`. Megatron retains its native process groups and collectives, including gradient statistics reductions and token count broadcasts. The main training processes keep IB disabled because MCCL hit device OOM in the first model-parallel reduction when they used RoCE. Their cross-node collectives use MCCL Socket via `MCCL_SOCKET_IFNAME` (default `bond0`). The PP workers enable and require the MCCL IB transport in their own environment. Check their logs for `NET/IB` and `GDRDMA` to verify the data path.

`PORT` selects the training rendezvous port. The eight worker rendezvous ports start at `PORT + 300`. Use `STEPS` and `RUN_TIMEOUT_SECONDS` for longer stability runs.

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

双机各用 8 张 S5000，先在两端准备同一代码版本、固定镜像、模型和 8192 token 数据。设置共享 `WORK`，指定 `MODEL_DIR`、`DATA_DIR`、`MASTER_ADDR`、`IMAGE` 和同名 `TRIAL`。每台机器按本机 GPU 顺序填写 8 对 `QWEN_ROCE_RAILS`，然后先启动 rank 1，再启动 rank 0。

跨机 PP 激活与梯度使用独立的 2-rank MCCL RoCE 组。每对默认通过对应网口做 TCP 引导，和 R74 一致。网口 IP 无法互通时，可用 `QWEN_ROCE_BOOTSTRAP_IFNAME` 指定 `bond0` 等可达接口。训练日志中的 `NET/IB` 与 `GDRDMA` 用于确认实际数据路径。梯度统计规约、token 计数广播等沿用 Megatron 原生通信。主进程启用 RoCE 时，MCCL 在首步模型并行规约中触发显存分配错误，所以主进程暂保留 IB 禁用，其跨机规约使用 MCCL Socket。独立 PP worker 在各自环境中启用并要求 MCCL IB 传输。

关闭 profiler 后使用相同的统计窗口和 `DEVICE_TFLOPS` 口径，默认值见 `configs/recipe.sh`。步时和 MFU 读本次生成的 `WORK/trials/TRIAL/project/results/`。
