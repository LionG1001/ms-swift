#!/usr/bin/env bash
# EP4 intra-node All-Gather/ReduceScatter bandwidth probe; run on each node.
#   TAG=... NODEID=r NODES=n MASTER=ip PORT=p bash run_probe_ep_ag.sh
set -u
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${TAG:?}" "${NODEID:?}" "${NNODES:?}" "${MASTER:?}" "${PORT:?}"
out="$root/collect/probe_ep_ag_$TAG"; mkdir -p "$out"
timeout 420 docker run --rm --runtime=mthreads --network=host --shm-size=32g \
    -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e MCCL_SOCKET_IFNAME=bond0 -e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET -e TORCH_MCCL_AVOID_RECORD_STREAMS=1 \
    -v "$root:/repro" -w /repro --entrypoint bash "$image" -c "stdbuf -oL torchrun --nnodes $NNODES --node_rank $NODEID --nproc_per_node 8 --master_addr $MASTER --master_port $PORT source/probe_ep_ag.py" \
    > "$out/node$NODEID.log" 2>&1
echo "node$NODEID rc=$?"
grep -a PROBE_RESULT "$out/node$NODEID.log" | cut -c1-320
echo "socket-transport connections: $(grep -a -c 'NET/Socket' "$out/node$NODEID.log")  p2p: $(grep -a -c 'via P2P' "$out/node$NODEID.log")"
grep -a -e Traceback -e "Error" "$out/node$NODEID.log" | grep -v 'Error loading' | head -3 | cut -c1-200
