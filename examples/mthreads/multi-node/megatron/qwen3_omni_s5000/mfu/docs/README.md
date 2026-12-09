# Qwen3-Omni-30B-A3B 全参 SFT @ MUSA S5000 — MFU 优化交付包（文档 + 构建/启动脚本）

| 交付物 | 位置 |
| --- | --- |
| **临时训练镜像说明**（京东模板） | `docs/临时训练镜像说明.md` |
| **镜像说明**（IMAGE.md：镜像内容、获取/构建/推送、运行要求、参数、验证） | `docs/IMAGE.md` |
| **项目 Guide**（环境 → 拉代码/镜像 → 准备模型 → 准备数据与预处理 → 启动训练 → 看结果 → 排错） | `docs/GUIDE.md` |
| 交付报告（结果、配置、实现、收益账、否决项、边界、kernel 侧剩余空间） | `docs/MFU优化交付报告.md` |
| 通信方案说明（跨节点流水线为什么从 MCCL 换到自研 TCP：替换范围、三条失败路径、gloo 对照、传输结构，含四张示意图） | `docs/MCCL替换TCP必要性与正当性说明.md`、`docs/img/` |
| 优化清单 / 逐条实验记录 / 分析报告 / 状态 | `docs/优化清单.md` `docs/优化实验记录.md` `docs/MUSA训练优化报告.md` `docs/campaign_state.json` |
| 京东规范镜像的构建上下文 | `jd_image_build/`：`Dockerfile`（京东 2026-11-10 配方 + 交付层，省略 torch4keras）、`verify_jd_image.sh`、`image-config.json`、`pip_base.txt`/`pip_jd.txt`（基底 vs 临时镜像的 pip 对比）、`build.log`、`launch.sh`、`run_node.sh`、`source/`（启动器 + 全部补丁 + 探针/trace 工具）、`base/scripts/`（stage 基底）、`deps/`（ace_alltoall、patch_megatron_logits、qwen_omni_utils、librosa…） |
| 证据 | `evidence/`：关键 A/B 试验全现场（r26/r27、r32/r33、r49、r61）、镜像验证运行（imgtest6 / jd_image_test）、配对 JSON、探针日志、trace 分析脚本 |

**不在包里**：镜像本体（已构建并打 tag 在构建机 10.121.120.6 上，见 IMAGE.md §2 推送）、京东工具包的 `assets/`（145 MB，从京东的 `jd-image-upload-tools.tar.gz` 复制到 `jd_image_build/assets/`，`manifest.json` 已附在包内用于 sha256 核对）。

## 结果

| 规模 | 配置 | 步时 | MFU |
| --- | --- | ---: | ---: |
| 双机 16 卡 | PP2×EP4×DP2，18/30 两段不重算，m=64，TCP 流水线，seccomp=unconfined | 82.1 s / 512 条 | **21.2%** |
| 单机 8 卡 | EP4×DP2，ACE 拷贝引擎同步 | 3.46 s / 8 条 | **15.7%** |

## 三步上手

```bash
# 1) 镜像：pull（推送后）或自行构建（见 IMAGE.md §2）
# 2) 数据与模型：见 GUIDE.md §3–§4（模型 ModelScope Qwen/Qwen3-Omni-30B-A3B-Instruct；基准 fixture 用 prepare_qwen_data.py 生成 manifest.json/train.jsonl）
# 3) 训练（node 1 先，node 0 几秒后；不传 knob = 交付配置）
WORK=/shared/qwen MODEL_DIR=$WORK/models/Qwen3-Omni-30B-A3B-Instruct DATA_DIR=$WORK/fixtures/qwen \
IMAGE=<临时镜像完整地址> MODE=pp NNODE=2 NODE_RANK=<0|1> MASTER_ADDR=<node0 ip> PORT=29870 TRIAL=run_$(date +%m%d_%H%M) bash run_node.sh
```

MFU = 全局 batch × 250.64 TFLOP ÷（第 6–10 步均步时 × 卡数 × 460 TFLOP/s）。
