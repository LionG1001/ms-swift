#!/usr/bin/env bash
# 4-node x 8-rank MCCL smoke test driver; run on every node.
#   node_rank=R TAG=... MASTER_ADDR=<node0> PORT=... [MCCL_*=...] bash run_probe_mccl32.sh
# RoCE env is applied unless SFT_RDMA=0. Extra MCCL_* variables in the
# environment are forwarded into the container verbatim.
set -u
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${node_rank:?}" "${MASTER_ADDR:?}" "${TAG:?}"; PORT="${PORT:-29785}"; NPROC="${NPROC:-8}"
out="$root/collect/probe_mccl32_$TAG"; mkdir -p "$out"
transport=()
if [[ "${SFT_RDMA:-1}" == 1 ]]; then
    transport=(--device=/dev/infiniband:/dev/infiniband -e MCCL_IB_HCA="${MCCL_IB_HCA:-mlx5_4:1}" -e MCCL_IB_GID_INDEX="${MCCL_IB_GID_INDEX:-3}" -e MCCL_IB_ROCE_VERSION_NUM="${MCCL_IB_ROCE_VERSION_NUM:-2}")
else
    transport=(-e MCCL_IB_DISABLE=1)
fi
extra=(); for v in $(env | grep -E '^MCCL_' | cut -d= -f1); do extra+=(-e "$v=${!v}"); done
timeout 420 docker run --rm --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 \
    -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 -e OMP_NUM_THREADS=2 -e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET \
    "${transport[@]}" "${extra[@]}" -v "$root:/repro" -w /repro \
    --entrypoint bash "$image" -c "stdbuf -oL -eL torchrun --nnodes 4 --node_rank $node_rank --nproc_per_node $NPROC --master_addr $MASTER_ADDR --master_port $PORT source/probe_mccl32.py" \
    > "$out/node$node_rank.log" 2>&1
echo "node$node_rank rc=$?"
grep -a PROBE_RESULT "$out/node$node_rank.log" | cut -c1-300
grep -a -i -e "stack smashing" -e "NET/IB :" -e "Using network" -e "MCCL WARN" "$out/node$node_rank.log" | sed 's/^.*\(MCCL INFO\|MCCL WARN\) //' | sort | uniq -c | sort -rn | head -4
grep -a -e Traceback -e "Error" -e "failed" "$out/node$node_rank.log" | grep -v 'Error loading' | head -3 | cut -c1-200
