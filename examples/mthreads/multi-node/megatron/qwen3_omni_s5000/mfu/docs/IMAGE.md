# 镜像说明：qwen-omni-mfu（Qwen3-Omni-30B-A3B 全参 SFT，MUSA S5000）

## 1. 镜像是什么

| 项 | 值 |
| --- | --- |
| 镜像名 | `joybuilder-test-cn-northwest-1.jcr.service.jdcloud.com/joybuilder-training/mthreads-opt-training-suite:v2.2.2-qwen3-omni-30b-a3b-v1-20261203-musa4.3.10-torch2.9.0-py3.12.13-ubuntu22.04-amd64`（已构建并打 tag，**未推送**：构建机 10.121.120.6 本地名 `mthreads-opt-training-suite:<同 tag>`，id `ea9d461deb66`；`docker login` 京东仓库后 push 即可） |
| 基底 | `registry.mthreads.com/mcconline/training-suite:v2.2.2`（四季青：`harbor.mthreads.com:4433/his-test/training-suite:v2.2.2`） |
| 镜像内容 | ① 京东训练镜像规范（2026-11-10 Dockerfile：系统/网络/RDMA 工具、Jupyter、code-server 4.105.1、SSH 22、LD_LIBRARY_PATH、libmusa 占位清理；**省略 torch4keras 那行 RUN**——它会 `pip install torch`，可能替换实测的 torch 栈）；② 交付层 `/opt/qwen-omni-mfu/`（约 8 MB）：启动器、补丁、基底脚本、依赖、文档。运行时栈与基底一致：pip 对比零删除零变更，新增 50 个均为 jupyter 系；torch/torch-musa 2.9.0.post1、ms-swift 4.5.3、Megatron Core 0.19.1、mcore-bridge 1.6.3、TE 2.13.0、triton 3.2.0+musa4.3.10、MCCL 2.11.4 |
| 大小 | 44.7 GB（基底 43.9 GB + 京东规范层 + 交付层） |
| 实测 | 见《临时训练镜像说明》§3 |

镜像内目录：

```
/opt/qwen-omni-mfu/
├── launch.sh        容器入口：校验挂载布局、填交付配置默认值、转交启动器
├── run_node.sh      宿主机侧启动脚本（每个节点一份，docker run 镜像）
├── IMAGE_ID         版本标记
├── source/          launch_pp.sh / launch_remote.sh / container_sft*.sh / qwen_*.py 补丁 / 探针 / trace 工具
├── base/scripts/    run_train_megatron.sh、sft_main.py、回调（启动器的 stage 基底）
├── deps/            ace_alltoall.py、patch_megatron_logits.py、flops_mbu.py（PYTHONPATH）
└── docs/            交付报告、项目 guide、优化清单、逐条记录
```

## 2. 获取镜像

- **推送**：镜像已在构建机 10.121.120.6（ops120006，有外网，docker 20.10.13）上构建并按京东命名规范打 tag。在该机上登录京东仓库后推送（需京东分配的账号；不要在命令里写明文密码）：

  ```bash
  TAG=v2.2.2-qwen3-omni-30b-a3b-v1-20261203-musa4.3.10-torch2.9.0-py3.12.13-ubuntu22.04-amd64
  TARGET=joybuilder-test-cn-northwest-1.jcr.service.jdcloud.com/joybuilder-training/mthreads-opt-training-suite:$TAG
  docker login joybuilder-test-cn-northwest-1.jcr.service.jdcloud.com
  docker push "$TARGET"        # 输出 digest: sha256:... 即成功
  ```
  推送前可按实际规范 `docker tag` 改名。

- **自行构建**（任何有外网的 docker 主机，约 4 分钟）：解压交付包的 `jd_image_build/`（Dockerfile + source/base/deps/docs + launch.sh/run_node.sh），把京东工具包 `jd-image-upload-tools.tar.gz` 里的 `assets/`（code-server、extensions、config.yaml）放进去：

  ```bash
  cd jd_image_build && cp -r /path/to/jd-image-upload-tools/assets .
  docker login registry.mthreads.com          # 拉基底需要（mcconline 仓库）
  BASE_IMAGE='registry.mthreads.com/mcconline/training-suite:v2.2.2'
  docker build --pull=false --network=host --build-arg "BASE_IMAGE=$BASE_IMAGE" -t mthreads-opt-training-suite:<tag> .
  bash verify_jd_image.sh                      # pip 对比基底 + 规范项检查
  ```

- 基底固定为 v2.2.2（Dockerfile FROM 默认值）；换基底版本等于换运行时栈，所有数字需重测。

## 3. 运行要求

- 节点：1 或 2 台，每台 8×MTT S5000 80 GiB；MUSA 驱动 3.3.8（实测）；docker + mthreads runtime；节点间网络可达（流水线 TCP 走 `bond0`，可用 `MCCL_IFNAME`/`TCP_IFNAME` 改）。
- 共享目录：两台机同一路径，挂在容器 `/repro`；其下（或单独挂载）放：
  - `models/Qwen3-Omni-30B-A3B-Instruct/`（含 `model.safetensors.index.json`）
  - `fixtures/qwen/`（含 `manifest.json`、`train.jsonl`、音频）
- 容器参数由 run_node.sh 固定：`--runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 --security-opt seccomp=unconfined`。
  **seccomp=unconfined 必须带**：内核 5.15 + runc 1.1.x 下默认 seccomp 会强制打开 SSB 缓解，步时 +3–4%。进容器后 `grep Speculation_Store_Bypass /proc/self/status` 应为 `thread vulnerable`。

## 4. 怎么启动

把 `run_node.sh` 放到每个节点（从包里取，或 `docker create` + `docker cp`），**node 1 先、node 0 几秒后**。`IMAGE` 传临时镜像完整地址（推送后各节点先 `docker pull`）：

```bash
IMAGE=joybuilder-test-cn-northwest-1.jcr.service.jdcloud.com/joybuilder-training/mthreads-opt-training-suite:v2.2.2-qwen3-omni-30b-a3b-v1-20261203-musa4.3.10-torch2.9.0-py3.12.13-ubuntu22.04-amd64
# 双机（交付配置，不传任何 knob = 21.2% 那套）
WORK=/shared/qwen  MODEL_DIR=$WORK/models/Qwen3-Omni-30B-A3B-Instruct  DATA_DIR=$WORK/fixtures/qwen \
MODE=pp NNODE=2 NODE_RANK=1 MASTER_ADDR=<node0-ip> PORT=29870 TRIAL=run_$(date +%m%d_%H%M) bash run_node.sh
# node 0：同一条命令，NODE_RANK=0

# 单机（15.7% 那套）
WORK=... MODEL_DIR=... DATA_DIR=... MODE=single NODE_RANK=0 MASTER_ADDR=127.0.0.1 PORT=29870 TRIAL=... bash run_node.sh
```

输出：`docker logs qwen-omni-<TRIAL>-n<r>`；训练日志 `WORK/trials/<TRIAL>/project/logs/*/train.node<r>.log`，步时看 `[s5000_metrics] step=` 行。

**MFU = 全局 batch × 250.64 TFLOP ÷（第 6–10 步均步时 × 卡数 × 460 TFLOP/s）**，双机 m=64 为 512 条/步。预期：双机 82 s/步（21.2%），单机 3.46 s/步（15.7%）。

## 5. 可调参数（传给 run_node.sh 的环境变量）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `MB_PER_RANK` | 64 | 每卡 micro-batch 数（全局 = ×8） |
| `RECOMP` | none | none / selective / moe / full |
| `LAYOUT` | uneven3 | uneven3=18/30（交付），uneven4=21/27，uneven5=19/29，even |
| `EP` | 4 | 专家并行度（节点内） |
| `ROUTER_DTYPE` | bf16 | bf16 combine（数值变更，见报告 §7） |
| `NO_COREATTN_RECOMP` | 1 | 关 core-attention 选择性重算 |
| `TCP_ASYNC` | 1 | 异步 TCP 暂存 |
| `STEPS` | 10 | 训练步数 |
| `DEVICES` | 0..7 | 可见 GPU |
| `MCCL_IFNAME` / `TCP_IFNAME` | bond0 | 网卡 |
| `SECCOMP` | unconfined | 设为 default 保留 Docker 的 seccomp |
| `PROFILE` | 0 | 1 = 第 4 步取 trace |
| `QWEN_GLOO_DEBUG` | 0 | 1 = 打印每次流水线收发等待 |

## 6. 验证记录

| 项目 | 结果 |
| --- | --- |
| pip 对比（`verify_jd_image.sh`，基底 vs 临时镜像） | 基底 402 包 → 452 包；**删除/变更 0**；新增 50 个全为 jupyter 系（jupyter、jupyterlab、notebook、ipykernel、tornado…）。torch/torch_musa 2.9.0.post1、megatron-core 0.19.1、transformer_engine 2.13.0、transformers 5.16.1、numpy 1.26.1、Jinja2 3.1.6 不变 |
| 京东规范项 | sshd `Port 22`；`/opt/code-server/bin/code-server` + config.yaml + extensions；tini/nc/iperf3/ibv_devinfo/jupyter 可用；LD_LIBRARY_PATH=`/usr/lib64/:/lib64/:/usr/lib:/usr/local/musa/lib:/usr/local/openmpi/lib`（ENV 与 .bashrc 一致）；0 字节 libmusa 占位 0 个；MTHREADS_VISIBLE_DEVICES=all |
| 交付层 | `/opt/qwen-omni-mfu/{launch.sh,run_node.sh,source,base,deps,docs}`；`qwen_omni_utils 0.0.9` 经 PYTHONPATH 可解析 |
| GPU 实跑 | 见《临时训练镜像说明》§3 |

## 7. 已知边界

- 间歇停滞（偶发某一步不动直到容器超时）与 TCP 建连重试：重起即可；长跑需外部 watchdog。`run_node.sh` 没有 2400 s 容器上限，由调用方管理。
- 跨时段 A/A 噪声约 ±2%，比较必须同时段配对。
- 数值变更：bf16 router/combine 与 bf16 Adam 矩。
