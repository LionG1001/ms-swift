#!/usr/bin/env bash
# Two-node p2p probe driver (run on each node).
#   node_rank=0|1 SFT_RDMA=1|0 TAG=... MASTER_ADDR=<node0> bash run_probe_p2p.sh <peer_ip>
# SFT_RDMA=1 selects mlx5_4:1 GID 3 (RoCE v2); 0 forces Socket.
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${node_rank:?}" "${MASTER_ADDR:?}" "${TAG:?}"
PORT="${PORT:-29780}"
out="$root/collect/probe_p2p_$TAG"; mkdir -p "$out"
transport=()
if [[ "${SFT_RDMA:-1}" == 1 ]]; then
    transport=(--device=/dev/infiniband:/dev/infiniband -e MCCL_IB_HCA=mlx5_4:1 -e MCCL_IB_GID_INDEX=3 -e MCCL_IB_ROCE_VERSION_NUM=2)
else
    transport=(-e MCCL_IB_DISABLE=1)
fi
timeout 400 docker run --rm --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 \
    -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
    -e OMP_NUM_THREADS=2 -e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET "${transport[@]}" -v "$root:/repro" -w /repro \
    --entrypoint bash "$image" -c "stdbuf -oL -eL torchrun --nnodes 2 --node_rank $node_rank --nproc_per_node 1 --master_addr $MASTER_ADDR --master_port $PORT source/probe_p2p.py" \
    > "$out/node$node_rank.log" 2>&1
echo "node$node_rank rc=$?"
grep -a PROBE_RESULT "$out/node$node_rank.log" | cut -c1-400
grep -a -i -e "NET/IB :" -e "Using network" "$out/node$node_rank.log" | sed 's/^.*MCCL INFO //' | sort -u | head -3
grep -a -e Traceback -e "Error" "$out/node$node_rank.log" | grep -v 'Error loading' | head -2 | cut -c1-160
