# 项目 Guide：Qwen3-Omni-30B-A3B 全参 SFT @ MUSA S5000（MFU 优化版）

从零到跑起来的全部步骤：环境 → 拉代码/镜像 → 准备模型 → 准备数据与预处理 → 启动训练 → 看结果 → 排错。每一步都是实际执行过的命令。

## 0. 结果先行

| 规模 | 配置 | 步时 | MFU |
| --- | --- | ---: | ---: |
| 双机 16 卡 | PP2×EP4×DP2，18/30 两段不重算，m=64，TCP 流水线，seccomp=unconfined | 82 s / 512 条 | **21.2%** |
| 单机 8 卡 | EP4×DP2，ACE 拷贝引擎同步 | 3.46 s / 8 条 | **15.7%** |

MFU = 全局 batch × 250.64 TFLOP ÷（第 6–10 步均步时 × 卡数 × 460 TFLOP/s）。

## 1. 环境要求

| 项 | 要求 |
| --- | --- |
| 机器 | 1–2 台，每台 8×MTT S5000 **80 GiB**；两台同网段、同一路径的共享目录 |
| 驱动 | MUSA 3.3.8（实测）；`mthreads` docker runtime 可用（`docker info \| grep mthreads`） |
| 容器 | `--runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 --security-opt seccomp=unconfined`（run_node.sh 已固定） |
| 内核/seccomp | 宿主机内核 < 5.15 且 runc < 1.2 时默认 seccomp 会强制开 SSB 缓解，步时 +3–4%。进容器验证：`grep Speculation_Store_Bypass /proc/self/status` 应为 `thread vulnerable` |
| 网络 | 流水线走 TCP（默认 `bond0`，2 机聚合 2.5–3 GB/s 即可）；RoCE/IB 不需要 |
| 磁盘 | 模型 ~60 GB，共享目录每 trial ~200 MB 日志/缓存 |

## 2. 拉代码与镜像

### 2.1 目录（ms-swift 仓库 examples/mthreads/multi-node/megatron/qwen3_omni_s5000/mfu/）

```
qwen_omni_mfu_docs_20261203.tar.gz            （项目共享/20261201/，NFS bundle/qwen_omni_mfu_docs_20261203/）
├── README.md                                 ← 包说明
├── jd_image_build/                           ← 京东规范镜像的构建上下文（不含京东工具包的 145 MB assets，从 jd-image-upload-tools.tar.gz 复制）
│   ├── Dockerfile  verify_jd_image.sh  image-config.json  pip_base.txt  pip_jd.txt
│   ├── launch.sh  run_node.sh                ← 容器入口 / 宿主机启动脚本（也在镜像 /opt/qwen-omni-mfu/）
│   ├── source/  base/  deps/                 ← 启动器、补丁、stage 基底脚本、依赖（进镜像 /opt/qwen-omni-mfu/）
│   └── docs/                                 ← 本 guide、镜像说明、临时镜像说明、报告、清单、逐条记录
└── evidence/                                 ← 关键 A/B 试验全现场 + 配对 JSON + 探针日志 + 镜像验证运行
```

**只需要三样东西就能复现**：本目录的脚本（`source/`、`base/scripts/`、`deps/`、`run_node.sh`、`launch.sh`、`Dockerfile`）+ 本 GUIDE + `IMAGE.md`。`docs/` 里其余文件（报告、实验记录、教案）和 `evidence/` 只是证据，**不是运行依赖**。

**唯一的硬性第三方依赖（仓库里没有、必须自己放进 `deps/`）**：`qwen-omni-utils >= 0.0.9`（swift 加载 Qwen3-Omni 模板必需）及其音频依赖 `librosa`、`audioread`、`pooch`。训练脚本启动时会检查 `qwen_omni_utils`，找不到就 `pip install`（`base/scripts/run_train_megatron.sh:80`）——**离线集群上这一步会直接失败**（imgtest5 的翻车点）。在任一有外网的机器上执行，然后把整个 `deps/` 一起带走：

```bash
# 在有外网、且有训练镜像的机器上（用 fetch_deps.sh，两步都要）：
bash fetch_deps.sh .          # pip install --target deps/ ...
bash trim_deps_in_image.sh .  # 删掉镜像已有的包，只留 qwen_omni_utils / librosa / audioread / pooch
ls deps/qwen_omni_utils-*.dist-info     # 必须存在；deps/ 里不应再有 numpy/scipy/pillow
```

**为什么要裁剪**：`pip install --target` 会把整个依赖闭包（numpy 2.5、scipy 1.18、pillow 13…）都拖进 `deps/`，而 `deps/` 在 `PYTHONPATH` 最前面，会**覆盖镜像里的 numpy 1.26.1 等运行时栈**。实测裁剪后 `deps/` 只剩 4 个 dist-info，import 时 numpy 回到镜像的 1.26.1。

`deps/` 里的 `ace_alltoall.py`、`patch_megatron_logits.py`、`flops_mbu.py` 是自研模块，已在仓库中。

下文 `IMAGE` 指镜像地址：正式交付的临时镜像见 `IMAGE.md` §1（推送后各节点 `docker pull`）；`run_node.sh` 的默认值是基底 `registry.mthreads.com/mcconline/training-suite:v2.2.2`，**用它只能跑方式 B（宿主机直跑启动器），方式 A 必须显式传 `IMAGE=<含 /opt/qwen-omni-mfu 的镜像>`**。

### 2.2 构建镜像（任何有外网的 docker 主机，约 4 分钟；已构建并打 tag 的正式镜像见 `IMAGE.md` §2 推送）

```bash
cd jd_image_build && cp -r /path/to/jd-image-upload-tools/assets .   # 京东工具包里的 assets（code-server、extensions、config.yaml）
docker login registry.mthreads.com                                     # 拉基底需要（mcconline 仓库）
BASE_IMAGE='registry.mthreads.com/mcconline/training-suite:v2.2.2'   # 四季青：harbor.mthreads.com:4433/his-test/training-suite:v2.2.2
docker build --pull=false --network=host --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  -t mthreads-opt-training-suite:v2.2.2-qwen3-omni-30b-a3b-v1-20261203-musa4.3.10-torch2.9.0-py3.12.13-ubuntu22.04-amd64 .
bash verify_jd_image.sh                                                 # pip 对比基底 + 京东规范项
```

镜像 = 京东训练镜像规范配方（2026-11-10 Dockerfile，省略 torch4keras）+ 交付层 `/opt/qwen-omni-mfu`，运行时栈与基底一致（pip 零变更）。推送后各节点 `docker pull`；详见 `IMAGE.md`。

### 2.3 宿主机脚本

每个节点一份 `run_node.sh`（包里已有；或在任一节点 `docker create --name x <image> true && docker cp x:/opt/qwen-omni-mfu/run_node.sh . && docker rm x`）。它只需要 docker 和镜像。

## 3. 准备模型

ModelScope 的 `Qwen/Qwen3-Omni-30B-A3B-Instruct`，逐文件 sha256 校验（包内 `source/fetch_verified.py`）：

```bash
WORK=/shared/qwen; mkdir -p $WORK/models
docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
  -v $WORK:/repro -w /repro --entrypoint bash <image> -c \
  'python /opt/qwen-omni-mfu/source/fetch_verified.py Qwen/Qwen3-Omni-30B-A3B-Instruct models/Qwen3-Omni-30B-A3B-Instruct --workers 8'
```

校验：`models/Qwen3-Omni-30B-A3B-Instruct/model.safetensors.index.json` 存在且分片齐全（launch.sh 启动时会再查一次）。已有模型直接放到 `$WORK/models/Qwen3-Omni-30B-A3B-Instruct/` 或通过 `MODEL_DIR=` 指给 run_node.sh。

## 4. 准备数据与预处理

### 4.1 MFU 基准 fixture（复现报告里的数字用这个）

一条 16 kHz / 16 bit / 单声道 PCM 语音（**任意长度即可**，脚本会把它重复到 56009 mel 帧；实验用的是一段 75 s 的语音，文件不在包里——用 `source/make_synthetic_wav.py OUT.wav 560` 可生成一段合成语音，或放任意 16 kHz 单声道 wav），用 Swift 的 `qwen3_omni` 模板编码成 **音频 7282 token + 文本，打包 8192，监督 907 token**，重复 192 行：

```bash
docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
  -v $WORK:/repro -w /repro -e PYTHONPATH=/opt/qwen-omni-mfu/deps -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --entrypoint bash <image> -c '
python /opt/qwen-omni-mfu/source/ensure_chat_template.py /repro/models/Qwen3-Omni-30B-A3B-Instruct
python /opt/qwen-omni-mfu/source/prepare_qwen_data.py --model /repro/models/Qwen3-Omni-30B-A3B-Instruct \
    --source /repro/fixtures_src/speech_16k_mono.wav --output /repro/fixtures/qwen --rows 192'   # 源 wav 由你准备，见上
ls -la $WORK/fixtures/qwen      # manifest.json  train.jsonl  speech_7282.wav
cat $WORK/fixtures/qwen/manifest.json   # seq_len=8192 audio_tokens=7282 audio_frames=5600 supervised_tokens=907
```

`manifest.json` 的四个数字会被 `container_sft*.sh` 读入 `S5000_SEQ_LEN / S5000_AUDIO_TOKENS / S5000_AUDIO_FRAMES / S5000_SUPERVISED_TOKENS`，并进入 MFU 计算。

### 4.2 真实数据

格式与 `train.jsonl` 相同：每行 `{"messages":[{"role":"user","content":"<audio>…"},{"role":"assistant","content":"…"}],"audios":["/repro/fixtures/xxx.wav"]}`（音频路径写容器内路径，16 kHz 单声道）。步骤：

1. 用 `prepare_qwen_data.py` 同样的模板逻辑处理你的数据（Swift `qwen3_omni` 模板，`max_length 16384`，`template.set_mode("train")`），输出到 `fixtures/<name>/`。
2. 重算 `manifest.json` 的 `seq_len / audio_tokens / audio_frames / supervised_tokens`（取 batch 内最大值；训练按打包长度计）。
3. `DATA_DIR=/path/fixtures/<name>` 传给 run_node.sh。序列长度变化时 MFU 的 250.64 TFLOP/序列常数需按新长度重算。

音频用 `wave` 读出后需是 16 kHz / 16 bit / 单声道；超长或过短按需裁剪或重复（脚本里的 `write_audio` 重复到 56009 mel 帧）。

## 5. 启动训练

两台机都执行，**node 1 先，node 0 几秒后**（node 0 负责在共享目录 stage 试验，node 1 等 `source.sha256`）：

```bash
WORK=/shared/qwen MODEL_DIR=$WORK/models/Qwen3-Omni-30B-A3B-Instruct DATA_DIR=$WORK/fixtures/qwen
MODE=pp NNODE=2 MASTER_ADDR=<node0-ip> PORT=29870
# 两台机必须用【完全相同】的 TRIAL：不要在各自主机上都跑 $(date)——两台机时钟差一分钟就会 stage 出
# 两个不同的目录、永远会合不了（2026-12-04 验证时踩到）。先定好名字再分别启动：
export TRIAL=run_1204_a
# node 1 先（10.121.32.17）
NODE_RANK=1 bash run_node.sh
# node 0 几秒后（10.121.32.16）
NODE_RANK=0 bash run_node.sh
```

不传任何 knob = 交付配置（`MB_PER_RANK=64 RECOMP=none EP=4 LAYOUT=uneven3 ROUTER_DTYPE=bf16 NO_COREATTN_RECOMP=1 TCP_ASYNC=1 STEPS=10`）。单机：`MODE=single NODE_RANK=0 MASTER_ADDR=127.0.0.1`。

启动后约 8 分钟出第 1 步（含 BASH_ENV 的 pip 重试与模型冷读），m=64 每步 ~82 s，10 步约 22 分钟。

## 6. 看结果与验证

- 日志：`docker logs qwen-omni-<TRIAL>-n<r>`；训练日志 `WORK/trials/<TRIAL>/project/logs/*/train.node<r>.log`。
- 步时：`grep 's5000_metrics\] step=' …/train.node0.log`，取第 6–10 步均值。
- 计算：`MFU = 全局 batch × 250.64 / (均步时 × 卡数 × 460) × 100%`，双机 m=64 全局 512。
- 预期：双机 82 ± 2 s（21.2%），单机 3.46 s（15.7%）。同时段 A/A 噪声 ±0.5%，跨时段 ±2%。
- **已按本 GUIDE 从零验证过一次（2026-12-04）**：只用本目录脚本 + 全新空 `WORK`（合成音频 → `prepare_qwen_data.py` → 从仓库目录 `docker build` 的镜像）→ 双机 10 步退出 0，稳态 **85.61 s → 20.37%**，与同时段对照（84.44 s）差 +1.4%，在噪声内；manifest 四个数字（8192 / 7282 / 56009 / 907）与报告一致。验证脚本：`fetch_deps.sh`、`trim_deps_in_image.sh`（根目录）。
- 数值门：loss 从 ~0.44 下降到 ~0.01（10 步，基准 fixture）；第 1 步出现 NaN 多为传输竞态/配置错误，重起并检查 §7。

## 7. 排错

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 容器一启动就退出，日志 `model missing` / `data missing` | 挂载布局不对 | 模型在 `/repro/models/Qwen3-Omni-30B-A3B-Instruct`，数据在 `/repro/fixtures/qwen`（或传 `MODEL_DIR`/`DATA_DIR`） |
| 两台机容器都起了但一直等不到第 1 步、`WORK/trials/` 下出现**两个**不同 trial 目录 | 两台机 `TRIAL` 不一致（各自主机上 `$(date)` 差了一分钟） | 两台机用同一个 `TRIAL`（先 `export` 再启动），删掉多余目录重跑 |
| 进容器后 numpy/scipy 版本和镜像不一样，或 import 报 ABI 错误 | `deps/` 里残留了 `pip --target` 拖进来的 numpy 等 | 跑 `trim_deps_in_image.sh`，只留 4 个包 |
| `test ! -e` 失败 / `source.sha256` 不出现 | 同名 trial 目录已存在 | 换 `TRIAL` 名，或 `mv WORK/trials/<TRIAL>` 改名（容器写过的文件 rm 不掉） |
| 启动卡在 pip 重试 | 镜像 BASH_ENV 的 `install qwen-omni-utils` 无外网 | 正常，等几分钟自动继续；有外网则秒过 |
| `mesh timeout … retry` | TCP 建连偶发 | 自动换端口重试，≤3 分钟；连续失败检查 `PORT+200..207` 是否被占 |
| 某一步停滞不前进 | MUSA 栈的间歇停滞 | `docker rm -f` 后重起；长跑需外部 watchdog |
| 第 1 步 NaN | 异步 TCP 旧版本的竞态（已修）或 bf16 配置错误 | 确认用的是本包的 `TCP_ASYNC=1` 实现；或临时 `TCP_ASYNC=0` 复测 |
| OOM（首段） | 首段 18 层是 80 GB 上限 | 不要加大 `LAYOUT` 首段层数；需省显存用 `RECOMP=moe`（会慢） |
| MFU 比预期低 3–4% | 容器没带 `seccomp=unconfined` | 不要传 `SECCOMP=default`；进容器核对 `Speculation_Store_Bypass` |

## 8. 文件落点

```
WORK/
├── models/Qwen3-Omni-30B-A3B-Instruct/     模型
├── fixtures/qwen/                          manifest.json train.jsonl speech_7282.wav
└── trials/<TRIAL>/
    ├── project/scripts/                    本次运行实际用的脚本（含按配置 sed 后的 run_train_megatron.sh、打完补丁的 sft_main.py）
    ├── project/logs/<TRIAL>-mcore-*/train.node{0,1}.log
    ├── project/results/<…>/metrics_rank*.json、profiler/（PROFILE=1）
    ├── source.sha256  trial.env  master.addr
    └── cache/node{0,1}/                    HF 缓存
```
