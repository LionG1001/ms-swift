#!/usr/bin/env bash
# Run the MCCL/compute overlap probe on two GPUs of this host inside the
# training-suite image. Usage: bash run_probe_overlap.sh [avoid_record_streams]
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
ars="${1:-1}"
out="$root/collect/probe_mccl_overlap_ars${ars}"
mkdir -p "$out"
timeout 600 docker run --rm --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 \
    -e MTHREADS_VISIBLE_DEVICES=0,1 -e MUSA_VISIBLE_DEVICES=0,1 \
    -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
    -e TORCH_MCCL_AVOID_RECORD_STREAMS="$ars" -e OMP_NUM_THREADS=2 \
    -e MCCL_DEBUG="${MCCL_DEBUG:-}" -e MCCL_DEBUG_SUBSYS="${MCCL_DEBUG_SUBSYS:-INIT,NET,GRAPH}" \
    -v "$root:/repro" --workdir /repro --entrypoint bash "$image" -c '
stdbuf -oL -eL torchrun --master_port 29799 --nproc_per_node=2 source/probe_mccl_overlap.py' \
    > "$out/probe.log" 2>&1
grep -a PROBE_RESULT "$out/probe.log" | sed 's/^PROBE_RESULT //' > "$out/result_rank.jsonl" || true
grep -a -e PROBE_RESULT -e Traceback -e Error "$out/probe.log" | grep -v 'Error loading' | cut -c1-400
# Transport selection lines (only when MCCL_DEBUG=INFO): "via P2P", "via SHM", "via NET".
grep -a -i -e "via " -e "Connected all" -e "comm .* rank .* nranks" -e "MCCL version" "$out/probe.log" | sed 's/^.*MCCL INFO //' | sort | uniq -c | sort -rn | head -12
