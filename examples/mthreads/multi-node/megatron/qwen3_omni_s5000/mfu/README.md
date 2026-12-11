# Qwen3-Omni-30B-A3B on two S5000 nodes

The default recipe trains the language and audio parameters in BF16, with the vision tower and aligner frozen. It uses a fixed 8192-token audio SFT fixture, global batch size 512, microbatch size 2, EP4, and two pipeline stages with 18 and 30 decoder layers.

## Prepare the hosts

Prepare two eight-GPU S5000 hosts that share a filesystem and can be reached over non-interactive SSH from the controller. Pull the pinned training-suite image on each host. Set shared paths, the optional SSH user, and each host's GPU-to-HCA map in [configs/hosts.sh](configs/hosts.sh). When running from a local checkout, stage the same example files on the shared volume and set `REMOTE_PACKAGE_DIR` to their absolute path on both workers.

Place the complete model snapshot in `MODEL_DIR`. Provide the audio Python dependencies in the image or through `AUDIO_DEPS_DIR`. Run `bash prepare_fixture.sh` from the staged example on one host to build the audio fixture on shared storage. You can pass a 16 kHz mono PCM16 WAV as the source. Use the validated model and fixture for byte-for-byte comparisons.

## Launch from one controller

Copy [hosts.2node.example](hosts.2node.example) to `hosts` and fill the two real host addresses in rank order. The first host supplies the rendezvous address. Run the following from the example directory:

```bash
bash launch_hosts.sh --check hosts
bash launch_hosts.sh hosts
```

Each pipeline GPU pair uses its own two-rank MCCL RoCE group for activations and gradients. The training processes keep their native Megatron collectives and use MCCL Socket for cross-host collectives. PP workers use MCCL's `WARN` log level by default. With `MCCL_DEBUG=INFO` in the training container environment, the PP worker logs show `NET/IB` and `GDRDMA`. The hostfile launcher defaults to the validated 100-step recipe with sparse local routing packets and compact expert permutation enabled. Profiling, checkpoint saves, and evaluation are disabled for this run. Use steps 6–100 and 81–100 with the same per-GPU FLOP denominator when comparing runs.

The launcher prints the controller log directory and the shared training directory. Check both node exit codes, then read `project/logs/` and `project/results/` under the shared trial directory. Interrupting the launcher requests a stop for this trial’s containers.

## 中文启动

按 rank 0、rank 1 的顺序把两个宿主机地址写入 `hosts`，每行使用 `HOST slots=8`。在控制端运行 `bash launch_hosts.sh --check hosts` 预检，再执行 `bash launch_hosts.sh hosts`。默认跑 100 步，启用稀疏路由包和紧凑置换。

## Local checks

```bash
for script in launch_hosts.sh prepare_fixture.sh run_node.sh launch.sh; do bash -n "$script"; done
python -B -m unittest discover -s tests -v
```
