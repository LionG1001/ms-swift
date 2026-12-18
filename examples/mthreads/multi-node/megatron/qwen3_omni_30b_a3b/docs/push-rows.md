# Publish part of each EP4 input directly to its consumers

The BF16 input has 16,384 rows with 2,048 values each. Each row is 4 KiB. This experiment changes where the data resides before [local scatter](local-input.md). It leaves the selected experts, probabilities, weights, arithmetic and fold order unchanged. It is disabled by default.

## Layout

Two EP4 groups share the eight local cards. The previous local-read path publishes 28 MiB locally and sends 36 MiB through four relay peers in the opposite group. The three peers in the same group do not receive any rows during publication.

Use half of the rows for direct access and half for relays. Within the direct interval, proactively send the first 2,048 rows to each of the three peers. The sender still keeps a complete copy of the direct half so independent reference reads remain possible. Use 48 thread blocks per destination. In the consume kernel read local input for the same source and destination, then use these locations for other sources.

| Input row | Path for a remote source | MiB per input |
|---|---|---:|
| 0–2047 | Read the pushed prefix on the consumer | 8 |
| 2048–8191 | Read from the original publisher | 24 |
| 8192–16383 | Read four 2,048-row stripes from relay peers | 32 |

Each pushed prefix starts at row `16384 + source_lane * 2048` in the receiver's allocation. These slots normally store contributions for the receiver's own EP4 fold. The release signal from the previous epoch precedes reuse. No concurrent relay from the opposite group can access these slots. Activation relays use the upper half of the original 64 MiB region. Fold relays begin after four full fold rows per token. Each incoming prefix has a different source lane. The optimized read is used only with local input enabled. The reference reads from publishers and relays without consulting pushed slots.

The extra writes move part of the payload to links that would otherwise be idle during publication. Peer writes, local memory traffic and waiting can offset the benefit. Measure the complete step with the target topology.

## Run and rollback

Deploy the same sources and environment on both hosts. The host launcher propagates the recipe keys and compiles the selected layout. Both EP4 groups verify the compiled choice, request and local input support before exchanging any data. Use fresh workers and a fresh WORK for each variant.

```bash
export QWEN_EP_FANOUT=1 QWEN_COMPACT_PERMUTATION=1 QWEN_LOCAL_ROUTE_PACKETS=1
export QWEN_ROUTE_IPC=1 QWEN_SELF_ROWS=1 QWEN_SKIP_EMPTY_FOLD=1
export QWEN_PUSH_ROWS=1
bash launch_hosts.sh hostfile
```

Set QWEN_PUSH_ROWS=0 and restart to restore the previous publication and scatter. Compare QWEN_PUSH_ROWS counts with QWEN_EP_FANOUT on all ranks when enabled. Require four forward and four backward QWEN_SELF_ROWS checks per rank, matching forward weights, no timeout, no OOM and no allocation retries. Check losses, gradients, router summaries and peak memory. This path targets the full-size input. A separately compiled last-layer compact buffer must retain its original dispatch path.

## 中文说明

发布阶段提前把每张卡输入的前 8 MiB 推送到同组另外三卡，复用同组归并阶段的空闲空间。余下 24 MiB 由原卡提供直读，32 MiB 通过另一组四张卡中转。两组共用中转空间，因此同机八卡的编译选项与开关必须一致。首次核验从原发布区独立取数，逐位核对输出和路由概率。留意不同拓扑下新增的写入和等待。默认关闭，设置 QWEN_PUSH_ROWS=0 后重启可回退。
