#!/usr/bin/env bash
# Two-node probe driver: run on each node.
#   node_rank=0 bash run_probe_xnode.sh            (MASTER_ADDR defaults to 10.121.32.16)
#   node_rank=1 bash run_probe_xnode.sh
# Modes: SFT_RDMA=1 mounts /dev/infiniband and selects mlx5_4:1 GID 3 (RoCE v2);
#        SFT_RDMA=0 forces Socket (MCCL_IB_DISABLE=1). One GPU per node (physical 0).
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${node_rank:?}" "${MASTER_ADDR:=10.121.32.16}" "${MASTER_PORT:=29790}" "${SFT_RDMA:=1}" "${TAG:=rdma}"
out="$root/collect/probe_xnode_$TAG"; mkdir -p "$out"
transport=()
if [[ "$SFT_RDMA" == 1 ]]; then
    transport+=(--device=/dev/infiniband:/dev/infiniband -e MCCL_IB_HCA=mlx5_4:1 -e MCCL_IB_GID_INDEX=3 -e MCCL_IB_ROCE_VERSION_NUM=2)
else
    transport+=(-e MCCL_IB_DISABLE=1)
fi
timeout 600 docker run --rm --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 \
    -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
    -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
    -e TORCH_MCCL_AVOID_RECORD_STREAMS=1 -e OMP_NUM_THREADS=2 -e PYTHONPATH=/repro/deps:/repro/source \
    -e MCCL_DEBUG=INFO "${transport[@]}" -v "$root:/repro" -w /repro \
    --entrypoint bash "$image" -c "stdbuf -oL -eL torchrun --nnodes 2 --node_rank $node_rank --nproc_per_node 1 --master_addr $MASTER_ADDR --master_port $MASTER_PORT source/probe_ace_overlap.py" \
    > "$out/node$node_rank.log" 2>&1
rc=$?
echo "node$node_rank rc=$rc"
grep -a PROBE_RESULT "$out/node$node_rank.log" | cut -c1-400
grep -a -i -e "NET/IB" -e "NET/Socket" -e "Using network" -e "via NET" "$out/node$node_rank.log" | sed 's/^.*MCCL INFO //' | sort | uniq -c | head -5
grep -a -e Traceback -e "Error" -e "failed" "$out/node$node_rank.log" | grep -v 'Error loading' | head -3 | cut -c1-200
