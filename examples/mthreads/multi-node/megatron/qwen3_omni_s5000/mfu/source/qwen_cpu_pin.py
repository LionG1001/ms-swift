"""CPU affinity for the pipeline ranks on the 2-socket EPYC hosts.

Topology (mthreads-gmi topo -m, 10.121.32.16): GPUs 0-3 sit on NUMA node 0
(cpus 0-63,128-191), GPUs 4-7 on node 1 (64-127,192-255). With 8 ranks per node
plus their TCP threads and MCCL helper threads, the scheduler migrates main
threads across sockets; the per-layer routing D2H sync then drains the launch
queue and the GPU waits on cross-socket kernel launches (~10 ms per layer per
micro-batch of launch gaps in the PP2 trace). QWEN_CPU_PIN=1 pins every rank's
main thread (and threads it spawns later) to its GPU's NUMA node, and the
pipeline TCP threads of local rank r to one dedicated core at the end of that
node's list (ranks 0-3: 60-63, ranks 4-7: 124-127).
"""

import os

NODE_CPUS = {0: set(range(0, 64)) | set(range(128, 192)), 1: set(range(64, 128)) | set(range(192, 239)) | set(range(240, 256))}
TCP_CORE = {0: 60, 1: 61, 2: 62, 3: 63, 4: 124, 5: 125, 6: 126, 7: 127}


def _local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))


def _node_of(local_rank):
    return 0 if local_rank < 4 else 1


def tcp_thread_cpus():
    """Dedicated core for the TCP helper threads of this rank (empty set = no pinning)."""
    if os.environ.get("QWEN_CPU_PIN", "0") != "1":
        return set()
    return {TCP_CORE[_local_rank() % 8]}


def install():
    if os.environ.get("QWEN_CPU_PIN", "0") != "1":
        return
    local_rank = _local_rank()
    node = _node_of(local_rank % 8)
    try:
        os.sched_setaffinity(0, NODE_CPUS[node])
    except (AttributeError, OSError) as exc:
        print(f"QWEN_CPU_PIN: sched_setaffinity failed: {exc!r}", flush=True)
        return
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"QWEN_CPU_PIN active: local rank {local_rank} -> NUMA node {node} ({len(NODE_CPUS[node])} cpus), TCP threads -> {sorted(tcp_thread_cpus())}", flush=True)
