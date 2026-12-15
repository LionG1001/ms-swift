## 双机 16 卡 S5000：Qwen3-Omni-30B-A3B 训练吞吐实验

独立目录 `examples/mthreads/multi-node/megatron/qwen3_omni_s5000/mfu36`，保留现有百步配方和 WORLD P2P 路径。新目录沿用 R74 的八路 RoCE，优化专家路由、注意力、音频前端和优化器状态搬运。回退时直接使用原 `mfu` 目录。

**一次超过 36%，交付复跑未稳定超过。** 语言和音频 BF16 训练，视觉与 aligner 冻结。专家隐藏态前向 INT8、反向 INT4（有损），不是纯 BF16 成绩。最终两轮反向抽样相对 L2 最大约 10.34%。独立纯 BF16 对照 w05 为 50.95677 秒、31.47955%，使用较早计算路径，不是对最终分支只切换通信精度。固定重复音频样本仅测吞吐，十步不验证收敛或训练质量。

|运行|第 6–10 步均值|逐步取 16 卡最慢后均值|MFU|packed token/s|首末 loss|
|---|---:|---:|---:|---:|---|
|sz36aa08 原始达标快照|44.53968 s|44.54105 s|36.0150%|94,170|0.436384 → 0.014170|
|sz36aa09 格式化后 Git 导出包|44.83668 s|44.83790 s|35.7764%|93,546|0.436384 → 0.013196|

两轮均关闭 profiler，完成十步，梯度有限、双端退出 0。首轮未发生分配重试；复测 rank 4 有 24 次显存分配重试，第十步 45.559 秒，保留该步。首段采样峰值达 81,804 / 81,920 MiB，其他输入可能 OOM。Git 包复测的 28 个脚本和依赖与实际运行归档逐字节一致。Linux 启动测试 5/5 通过；Windows 上依赖 Bash 的测试未通过，复现请用 Linux。

## 计量与核验

全局 batch 512，微批 2，序列 8192，PP2（18/30）、EP4、DP8、TP1。以主记录第 6–10 步平均秒数 `s` 计算：`MFU% = 512 × 250.64 / (16 × 500 × s) × 100`；`packed token/s = 4194304 / s`。每卡峰值固定 500 TFLOP/s。每个实验只取一个完整窗口，不按最快步筛选。

## 提交和性能索引

每行以归档快照重建独立提交，非逐提交重新跑分。a03 指 szr74a03，其余实验名加 sz36 前缀。相邻差值按 `前项秒数 / 后项秒数 − 1`；有联合改动的不拆分收益，微小变化可能属于波动。每轮五步明细见 `mfu36/benchmarks.json`。

|优化项|PR commit|对照口径|实测结果|
|---|---|---|---|
|隔离 R74 基线|[854885ed](https://github.com/SISCHOI/ms-swift/commit/854885edf0fc74165502f54f1084e86533e2ac5e)|原 6108996d 目录树|源码树一致，无独立提速|
|识别 X10000 设备名|[5c2b7121](https://github.com/SISCHOI/ms-swift/commit/5c2b71211db5372182ba462e5a856578e1783f3d)|启动兼容|保留空卡检查，不归因|
|逆序登记本地专家，按逻辑顺序连续累加梯度|[8105afae](https://github.com/SISCHOI/ms-swift/commit/8105afaedc1c4a0fd9dc0dfd1da7d70ab2936b5f)|a03 → o01；存储顺序改变，首步 loss 有差异|54.72134 → 53.87457 秒/步，吞吐 +1.57%|
|直接使用注意力输出和上游梯度的步幅|[ae900ee6](https://github.com/SISCHOI/ms-swift/commit/ae900ee694211cad85807fd43f08a30b59706f8a)|o01 → s01|53.87457 → 53.66073 秒/步，吞吐 +0.40%|
|按专家物理归属交换定长路由包|[f22eb441](https://github.com/SISCHOI/ms-swift/commit/f22eb44199c7d5ce73f1ba779855d54dee76fa3f)|s01 → r01|53.66073 → 52.98763 秒/步，吞吐 +1.27%|
|末段保留最后 20 层专家激活|[d80d344e](https://github.com/SISCHOI/ms-swift/commit/d80d344ed91d89f96c4365d440a4b4222b09f8dc)|r01 → m02|52.98763 → 52.64257 秒/步，吞吐 +0.66%|
|直接使用连续专家张量计算两路梯度|[2d7f7ee3](https://github.com/SISCHOI/ms-swift/commit/2d7f7ee3036d7885ebc040a12bf0a9193285b3a8)|m02 → f01|52.64257 → 52.44581 秒/步，吞吐 +0.38%|
|在聚合隐藏态前回传专家行数|[f9d22029](https://github.com/SISCHOI/ms-swift/commit/f9d22029e3e8bea77824d29750fd5b936f213ac9)|f01 → c02|52.44581 → 52.13978 秒/步，吞吐 +0.59%|
|每 128 个元素共享缩放因子，启用有损 INT8 专家通信|[0826e3d4](https://github.com/SISCHOI/ms-swift/commit/0826e3d4ca9a2c7c17acacd7ee2e5ad0a6fc5e07)|c02 → q02；从 BF16 切 INT8，精度改变|52.13978 → 50.86566 秒/步，吞吐 +2.50%|
|将首层单通道音频卷积展开为九列投影|[350ca63b](https://github.com/SISCHOI/ms-swift/commit/350ca63b64d4822cd88800fe43a31eb5af89ff8c)|q02 → u02|50.86566 → 50.08375 秒/步，吞吐 +1.56%|
|扩展末段保留范围到 26 层并比对音频投影|[9a51da56](https://github.com/SISCHOI/ms-swift/commit/9a51da56616e30125349462fa9df07335ac72677)|u02 → u04；激活容量与音频对照联合|50.08375 → 49.84434 秒/步，吞吐 +0.48%|
|仅反向两路改用每 32 元素分组的有损 INT4 通信|[889dc248](https://github.com/SISCHOI/ms-swift/commit/889dc248052e951d1cfd5ed2879994d572081557)|u04 → v02；反向精度改变；单组微测 RS 1.90→1.28 ms|49.84434 → 49.08984 秒/步，吞吐 +1.54%|
|向量化音频帧分块和补零|[436b6235](https://github.com/SISCHOI/ms-swift/commit/436b6235648d293e011d31eed77ece0e68e75645)|v02 → w01|49.08984 → 48.87535 秒/步，吞吐 +0.44%|
|统一使用 MATE 专家前向并复用设备行数|[7d21659f](https://github.com/SISCHOI/ms-swift/commit/7d21659f9540d38123ef4527eeb47feba195b543)|w01 → w04；分组行数与前向后端联合|48.87535 → 47.90876 秒/步，吞吐 +2.02%|
|前向 INT8 解码直接写入专家排列|[936c5a4a](https://github.com/SISCHOI/ms-swift/commit/936c5a4a73c4afd02d9d342e58f903c24dbb7672)|w04 → x04|47.90876 → 47.85162 秒/步，吞吐 +0.12%|
|反向 INT4 解码复用逆索引|[886107fd](https://github.com/SISCHOI/ms-swift/commit/886107fd97de9827efc720642da802fbd8cfb096)|x04 → x05|47.85162 → 47.48392 秒/步，吞吐 +0.77%|
|合并专家前缀回填、逆索引和路由权重搬运|[2921a425](https://github.com/SISCHOI/ms-swift/commit/2921a425a55470cbb34e09da87ba5bea638b7f6a)|x05 → x06；中间实现，无独立提速|47.48392 → 47.48960 秒/步，吞吐 -0.01%|
|将专家行映射与隐藏态异步收集重叠|[60ad1c32](https://github.com/SISCHOI/ms-swift/commit/60ad1c3277b20c11dfc347342dddb3ceb23d786e)|x06 → x09|47.48960 → 47.34713 秒/步，吞吐 +0.30%|
|合并前向专家输出归并与 INT8 打包|[3e98775d](https://github.com/SISCHOI/ms-swift/commit/3e98775d1d55e1ea7a10f8e87bb7ebf0a302076a)|x09 → y01；中间实现，无独立提速|47.34713 → 47.36807 秒/步，吞吐 -0.04%|
|共享紧凑路由表并融合梯度归并和 INT4 打包|[3149f72c](https://github.com/SISCHOI/ms-swift/commit/3149f72c78b5780166c1d593982b5486d7737f38)|y01 → y02|47.36807 → 46.35489 秒/步，吞吐 +2.19%|
|首段仅重算本地专家并保留末段全部 SwiGLU|[7cb9fcb9](https://github.com/SISCHOI/ms-swift/commit/7cb9fcb9c5e4bcbca5956badd1fbb636016b34e6)|y02 → y03；首末段联合|46.35489 → 46.15647 秒/步，吞吐 +0.43%|
|将反向 INT4 缩放因子从 FP32 改为 BF16|[571d7da3](https://github.com/SISCHOI/ms-swift/commit/571d7da3f9e0ad09f4a434277bbc6912f5cf45d6)|y03 → y05；缩放精度改变|46.15647 → 45.99850 秒/步，吞吐 +0.34%|
|融合注意力 Q/K RMSNorm 输入和权重梯度|[4f5356fb](https://github.com/SISCHOI/ms-swift/commit/4f5356fbca181c530e441fa6876b80304b766e5a)|y05 → z01|45.99850 → 45.74549 秒/步，吞吐 +0.55%|
|覆盖两处 2048 列 RMSNorm 反向入口|[0dd525b3](https://github.com/SISCHOI/ms-swift/commit/0dd525b3a6b4a5d64eebc20f27f144a5465ec04d)|z01 → z03|45.74549 → 45.60271 秒/步，吞吐 +0.31%|
|从混合投影直接归一化 Q/K 并恢复首层完整重算|[70edfcce](https://github.com/SISCHOI/ms-swift/commit/70edfcce7d085061afcb6baa7c38dc2e444cf3cb)|z03 → z05；投影与重算联合，规避分配重试|45.60271 → 45.39205 秒/步，吞吐 +0.46%|
|融合成对旋转位置编码和 Q/K 归一化|[2a309bdb](https://github.com/SISCHOI/ms-swift/commit/2a309bdbab30c2e58d5b0e80fc83d7d755219578)|z05 → z06|45.39205 → 45.18076 秒/步，吞吐 +0.47%|
|在两个优化器更新后统一收集参数|[157225f7](https://github.com/SISCHOI/ms-swift/commit/157225f77af0597a699dbbbc32e44ca037c9f950)|z06 → z09|45.18076 → 45.01778 秒/步，吞吐 +0.36%|
|在首段最后一个微批反向预取优化器状态|[72949fb7](https://github.com/SISCHOI/ms-swift/commit/72949fb75d25ab9c12e4a2eb4f4499ff7877d6f5)|z09 → aa01|45.01778 → 44.91598 秒/步，吞吐 +0.23%|
|将两段优化器状态换出与首微批前向重叠|[c44ee638](https://github.com/SISCHOI/ms-swift/commit/c44ee6382c5d969975f058ba081c407126298b22)|aa01 → aa02|44.91598 → 44.83826 秒/步，吞吐 +0.17%|
|让 FlashAttention 直接读取原始 Q/K/V 视图|[6dbb2495](https://github.com/SISCHOI/ms-swift/commit/6dbb24957bb214c533abe6273a8d5e8ed61d0fcb)|aa02 → aa04；单卡合成前反向 13.26→12.22 ms|44.83826 → 44.74173 秒/步，吞吐 +0.22%|
|利用布局节余将首层改回本地专家重算|[d25f2477](https://github.com/SISCHOI/ms-swift/commit/d25f2477344fa9e123d898b7c0ef338c62506482)|aa04 → aa05|44.74173 → 44.60220 秒/步，吞吐 +0.31%|
|提前压缩路由索引并调整解码和归约线程组|[14a73460](https://github.com/SISCHOI/ms-swift/commit/14a73460d4f667385abd0fe2eca8024922a45906)|aa05 → aa08；索引与调度联合；单卡解码 0.608→0.598 ms|44.60220 → 44.53968 秒/步，吞吐 +0.14%|
|格式化及交付包复测|[b05b7147](https://github.com/SISCHOI/ms-swift/commit/b05b714735b33ef59de35b822be15a771896fcfa)|aa08 → aa09；无独立优化，含分配重试|44.53968 → 44.83668 秒/步，吞吐 -0.66%|

复现命令、镜像、输入指纹和检查方法见新目录 README。未提交模型、数据、机器地址或原始集群日志。
