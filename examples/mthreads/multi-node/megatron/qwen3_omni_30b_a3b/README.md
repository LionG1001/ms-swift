# Qwen3-Omni-30B-A3B on two MUSA nodes

The default recipe trains the language and audio parameters in BF16, with the vision tower and aligner frozen. It uses a fixed 8192-token audio SFT fixture, global batch size 512, microbatch size 2, EP4, and two pipeline stages with 17 and 31 decoder layers.

The [BF16 delivery recipe](docs/bf16-delivery.md) describes dependencies, validation, numerical limitations and rollback. The combined defaults apply to the hostfile launcher. Component notes describe the isolated switches.

## Launch

From the shared example directory, edit [hostfile](hostfile) and start the job once:

```bash
vi hostfile
bash launch_hosts.sh hostfile
```

Enter one reachable training address per line, rank 0 first. The launcher also accepts `HOST slots=8`. It checks both nodes before starting 100 steps. Run `bash launch_hosts.sh --check hostfile` to perform only the checks.

[Experimental last-block compaction](docs/last-compact.md) keeps all keys and values for audio SFT with sparse supervision. The host preset enables both compact execution and sparse backward.

**Prepared training Pods.** Run the command inside either of two eight-GPU training-suite Pods. Mount the example, model and fixture at the same paths on both Pods. The launcher uses Open MPI 5 and passwordless SSH with registered host keys to start one torchrun supervisor per Pod. Configure the SSH port (`POD_SSH_PORT`, default 22) in [configs/hosts.sh](configs/hosts.sh) and the bootstrap interface (`MCCL_SOCKET_IFNAME`) in [configs/recipe.sh](configs/recipe.sh). The default Pod workspace is the shared example directory. Place the model at `models/Qwen3-Omni-30B-A3B-Instruct` and the prepared fixture at `fixtures/qwen`, or set `MODEL_DIR` and `DATA_DIR`. The image or `AUDIO_DEPS_DIR` must provide the audio dependencies.

[Direct prefix publication for EP4](docs/push-rows.md) optionally sends part of each input to peers while publishing relay stripes. Only regular 16,384-row layers use prefix publication.

**Docker hosts.** From a host controller, the same command uses SSH and the pinned Docker image. Configure `WORK`, the input paths and SSH user in [configs/hosts.sh](configs/hosts.sh). When launching from a local checkout, set `REMOTE_PACKAGE_DIR` to the shared copy of the example on the workers. To prepare a fixture on a Docker host, run `bash prepare_fixture.sh` with an optional 16 kHz mono PCM16 WAV. Kubernetes selects the Pod launcher automatically. Set `LAUNCH_BACKEND=pod` or `docker` to select it explicitly.

[MATE row-count reuse](docs/mate-splits.md) uses counts from sparse dispatch in both expert gradient projections.

**Pipeline communication.** The pinned training-suite image runs ms-swift's default batched P2P inside each training process. It uses the WORLD process group with the opposite pipeline rank as the peer. Allow access to RDMA devices on both nodes. MCCL selects the RoCE interfaces automatically. Set `MCCL_SOCKET_IFNAME` to a reachable bootstrap interface. The launcher reserves only the rendezvous port. Dataset caches use a local temporary directory on each node, so the shared volume does not need to support dataset locks.

The hostfile launcher defaults to a 100-step run with sparse local routing packets and compact expert permutation enabled. Profiling, checkpoint saves, and evaluation are disabled for this run. Use steps 6–100 and 81–100 with the same per-GPU FLOP denominator when comparing runs.

The launcher prints the control and training directories. The trial contains the effective configuration in `trial.env`, node logs in `project/logs/` and step metrics in `project/results/`.

## Expert placement

[Adaptive EP4 placement](docs/adaptive-ep.md) uses the previous step’s traffic. It follows the existing `QWEN_EXPERT_PLACEMENT` setting and can change BF16 summation order.

## 中文启动

支持 56 和 60 MP，运行时按设备选择联合 FA 的网格和专家分桶。默认关闭额外的预热精度对照，保留小专家 TE 校正、通信顺序校准和运行时安全检查。需要复核精度时运行 `QWEN_VERIFY_WARMUP=1 bash launch_hosts.sh hostfile`。开启后会额外分配参考张量，显存紧张时请先用默认配置。

默认按[百步配方](docs/bf16-delivery.md)启动，无需另行加载实验环境变量。该组合限定在双机、每机 8 卡、17/31 分层和固定音频样本。末层稀疏反向的完整梯度存在数值差异。使用 `OMNI_BF16_DELIVERY=0 bash launch_hosts.sh hostfile` 关闭整套新增默认值。

进入共享示例目录，编辑 `hostfile`，每行一个训练节点地址，第一行为 rank 0。执行 `bash launch_hosts.sh hostfile` 即可启动两机 16 卡。只做预检时执行 `bash launch_hosts.sh --check hostfile`。

在已配置好的两个 training-suite Pod 中，可从任一 Pod 发起。在宿主机上使用同一入口启动 Docker。首次部署时，在 `configs/hosts.sh` 配置共享路径和 SSH 端口，并在 `configs/recipe.sh` 中确认引导网口 `MCCL_SOCKET_IFNAME`。两台机器都需要可用的 RDMA 设备和免密 SSH。后续更换同配置机器只需修改 `hostfile`。

固定镜像中的 ms-swift 在训练进程内使用 WORLD 组，只向配对的流水线 rank 收发张量。MCCL 自动选择 RoCE 网卡。启动脚本只预留分布式初始化端口 `PORT`。每台机器在本地临时目录中缓存数据集。

[Q/K 归一化反向](docs/flat-qk.md) 在形状和数据类型匹配时自动将梯度写入分组投影布局。

[Audio chunk packing](docs/audio-boundaries.md) copies each utterance once and caches only length-dependent indices. The host preset enables packing.

## Local checks

```bash
for script in launch_hosts.sh prepare_fixture.sh run_node.sh launch.sh; do bash -n "$script"; done
python -B -m unittest discover -s tests -v
```

[EP4 row restoration and reduction](docs/ep-fold.md) automatically calibrates the BF16 reduction order when peer exchange starts.

The hostfile launcher enables [EP4 peer exchange](docs/ep-fanout.md) with two samples per microbatch, compact permutation and local packets. Use `QWEN_EP_FANOUT=0` on hosts without full peer access.

EP4 peer exchange uses [contiguous expert weight views](docs/physical-ep.md) for eligible BF16 projections.

The host preset uses [MATE expert projections](docs/mate-forward.md) with TE correction for small experts. Extra warmup comparisons default to off. To reproduce the reference checks (including 128 expert projections per rank), use `QWEN_VERIFY_WARMUP=1 bash launch_hosts.sh hostfile`. See [device selection and diagnostics](docs/bf16-delivery.md#device-selection-and-diagnostics). The standalone worker fallback uses TE.
