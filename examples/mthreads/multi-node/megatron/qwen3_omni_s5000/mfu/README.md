# Qwen3-Omni-30B-A3B on two MUSA nodes

The default recipe trains the language and audio parameters in BF16, with the vision tower and aligner frozen. It uses a fixed 8192-token audio SFT fixture, global batch size 512, microbatch size 2, EP4, and two pipeline stages with 17 and 31 decoder layers.

## Launch

From the shared example directory, edit [hostfile](hostfile) and start the job once:

```bash
vi hostfile
bash launch_hosts.sh hostfile
```

Enter one reachable training address per line, rank 0 first. The launcher also accepts `HOST slots=8`. It checks both nodes before starting 100 steps. Run `bash launch_hosts.sh --check hostfile` to perform only the checks.

**Prepared training Pods.** Run the command inside either of two eight-GPU training-suite Pods. Mount the example, model and fixture at the same paths on both Pods. The launcher uses Open MPI 5 and passwordless SSH with registered host keys to start one torchrun supervisor per Pod. Configure the SSH port (`POD_SSH_PORT`, default 22), bootstrap interface (`MCCL_SOCKET_IFNAME`) and both GPU-to-HCA maps once in [configs/hosts.sh](configs/hosts.sh). The default Pod workspace is the shared example directory. Place the model at `models/Qwen3-Omni-30B-A3B-Instruct` and the prepared fixture at `fixtures/qwen`, or set `MODEL_DIR` and `DATA_DIR`. The image or `AUDIO_DEPS_DIR` must provide the audio dependencies.

**Docker hosts.** From a host controller, the same command uses SSH and the pinned Docker image. Configure `WORK`, the input paths, SSH user and GPU-to-HCA maps in [configs/hosts.sh](configs/hosts.sh). When launching from a local checkout, set `REMOTE_PACKAGE_DIR` to the shared copy of the example on the workers. To prepare a fixture on a Docker host, run `bash prepare_fixture.sh` with an optional 16 kHz mono PCM16 WAV. Kubernetes selects the Pod launcher automatically. Set `LAUNCH_BACKEND=pod` or `docker` to select it explicitly.

Each pipeline GPU pair uses its own two-rank MCCL RoCE group for activations and gradients. The training processes keep their native Megatron collectives and use MCCL Socket for cross-host collectives. PP workers use MCCL's `WARN` log level by default. With `MCCL_DEBUG=INFO` in the training container environment, the PP worker logs show `NET/IB` and `GDRDMA`. The hostfile launcher defaults to a 100-step run with sparse local routing packets and compact expert permutation enabled. Profiling, checkpoint saves, and evaluation are disabled for this run. Use steps 6–100 and 81–100 with the same per-GPU FLOP denominator when comparing runs.

The launcher prints the control and training directories. The trial contains the effective configuration in `trial.env`, node logs in `project/logs/` and step metrics in `project/results/`.

## 中文启动

进入共享示例目录，编辑 `hostfile`，每行一个训练节点地址，第一行为 rank 0。执行 `bash launch_hosts.sh hostfile` 即可启动两机 16 卡。只做预检时执行 `bash launch_hosts.sh --check hostfile`。

在已配置好的两个 training-suite Pod 中，可从任一 Pod 发起。在宿主机上使用同一入口启动 Docker。首次部署时，在 `configs/hosts.sh` 配好共享路径和两端的 RoCE 网卡映射；Pod 还需要配置双向免密 SSH 端口和引导网口。后续更换同配置机器只需修改 `hostfile`。

## Local checks

```bash
for script in launch_hosts.sh prepare_fixture.sh run_node.sh launch.sh; do bash -n "$script"; done
python -B -m unittest discover -s tests -v
```
