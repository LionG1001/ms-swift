# deps/

本目录放**自研**的 Python 模块，容器里通过 `PYTHONPATH=<root>/deps` 可见：

| 文件 | 作用 |
| --- | --- |
| `ace_alltoall.py` | 拷贝引擎（ACE）All-to-All 封装，单机参数 All-Gather / 梯度 ReduceScatter 走它（`qwen_ace_sync.py` 调用） |
| `patch_megatron_logits.py` | 让 Megatron 的 logits 切分与 swift 的 loss 对齐 |
| `flops_mbu.py` | 每条序列的有效 FLOPs（MFU 分子）与 MBU 计算 |
| `patch_moe_a2a_overlap.py` | A2A 分发器的 overlap 补丁（实测不可用，保留作对照） |

**以下第三方依赖是硬性的、且不在本 git 目录里**（镜像 `/opt/qwen-omni-mfu/deps/` 里有，但只用仓库目录重建镜像时必须自己装）：

```bash
pip install --target ./deps qwen-omni-utils librosa audioread pooch
```

`qwen-omni-utils` 是 swift 加载 Qwen3-Omni 模板/音频处理必需的；`run_train_megatron.sh` 启动时检查 `importlib.metadata.version("qwen_omni_utils")`，找不到会尝试 `pip install`，离线环境请提前放好。