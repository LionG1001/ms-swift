#!/usr/bin/env bash
# Starts one node of an isolated, bounded training trial.
set -euo pipefail

model=$1
trial=$2
node_rank=$3
devices=$4
image=$5
master=$6
port=$7
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
[[ "$trial" =~ ^[a-zA-Z0-9_-]+$ && "$node_rank" =~ ^[01]$ && "$devices" =~ ^[0-7](,[0-7])*$ ]]
run="$root/trials/$trial"
test -d "$run/project/scripts"
state="$run/node$node_rank"
[[ -n "$state" ]]
test ! -e "$state.exit"

finished() {
    local code=$?
    printf '%s\n' "$code" > "$state.exit"
}
trap finished EXIT

case "$model" in
    glm) model_dir="${GLM_MODEL_PATH:-$root/models/GLM-4.7-Flash}" ;;
    qwen)
        model_dir="$root/models/Qwen3-Omni-30B-A3B-Instruct"
        test -s "$root/fixtures/qwen/manifest.json"
        ;;
    *) exit 2 ;;
esac
python3 - "$model_dir" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
missing = sorted(name for name in shards if not (root / name).is_file())
if missing:
    raise SystemExit(f"Missing {len(missing)} of {len(shards)} model shards: {', '.join(missing[:4])}")
print("model shard index complete",len(shards))
PY

printf 'host=%s model=%s node=%s devices=%s addr=%s port=%s\n' \
    "$(hostname)" "$model" "$node_rank" "$devices" "$master" "$port"
docker image inspect --format 'image={{.Id}}' "$image"
stats=$(mthreads-gmi)
IFS=, read -ra ids <<< "$devices"
for id in "${ids[@]}"; do
    if awk -v gpu="$id" '/Processes:/{p=1} p && $1==gpu && $2 ~ /^[0-9]+$/{busy=1} END{exit !busy}' <<< "$stats"; then
        printf 'GPU %s already has an active process\n' "$id" >&2
        exit 4
    fi
done

if [[ "$node_rank" == 0 ]] && ss -ltn "( sport = :$port )" | grep -q LISTEN; then
    echo "Rendezvous port $port is in use" >&2
    exit 5
fi

logical_devices=$(seq -s, 0 "$((${#ids[@]} - 1))")
mounts=(-v "$root:/repro")
transport=()
if [[ "$model" == qwen && "${SFT_RDMA:-0}" == 1 ]]; then
    test -c /dev/infiniband/rdma_cm
    transport+=(--device=/dev/infiniband:/dev/infiniband
        -e MCCL_IB_HCA="${SFT_RDMA_HCAS:-mlx5_4:1}"
        -e MCCL_IB_GID_INDEX=3
        -e MCCL_DEBUG=INFO -e MCCL_DEBUG_SUBSYS=INIT,NET
        -e MCCL_DEBUG_FILE="/repro/trials/$trial/mccl-%h-%p.log")
fi
if [[ "$model" == glm && "$model_dir" == /mnt/his_test/models/* ]]; then
    mounts+=(-v /mnt/his_test/models:/mnt/his_test/models:ro -e GLM_MODEL_PATH="$model_dir")
elif [[ "$model" == glm && "$model_dir" == "$run/smoke_model" ]]; then
    mounts+=(-e GLM_MODEL_PATH="/repro/trials/$trial/smoke_model")
elif [[ "$model" == glm && "$model_dir" != "$root/models/GLM-4.7-Flash" ]]; then
    echo "GLM model path is outside the configured model mounts" >&2
    exit 2
fi

# 2400 s covers a cold first read of the 70 GB checkpoint from NFS; a finished
# trial exits as soon as training completes, well before the cap.
timeout --signal=INT --kill-after=30s 2400s docker run --rm \
    --name "musa-sft-$trial-n$node_rank" --runtime=mthreads --network=host \
    --shm-size=16g --ulimit memlock=-1 \
    -e MTHREADS_VISIBLE_DEVICES="$devices" -e MUSA_VISIBLE_DEVICES="$logical_devices" \
    -e NPROC_PER_NODE="${#ids[@]}" -e NODE_RANK="$node_rank" \
    -e MASTER_ADDR="$master" -e MASTER_PORT="$port" \
    -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
    ${MCCL_ACE_COLL_BACKEND:+-e MCCL_ACE_COLL_BACKEND="$MCCL_ACE_COLL_BACKEND"} \
    -e GLM_BATCH="${GLM_BATCH:-1}" -e TRIAL_STEPS="${TRIAL_STEPS:-10}" \
    -e GLM_DS_CONFIG="${GLM_DS_CONFIG:-zero3}" \
    -e S5000_PROFILE="${S5000_PROFILE:-1}" \
    -e SFT_QWEN_SYNC_DTOH="${SFT_QWEN_SYNC_DTOH:-0}" \
    -e SFT_QWEN_DISPATCHER="${SFT_QWEN_DISPATCHER:-alltoall}" \
    -e EXP_AVG_DTYPE="${EXP_AVG_DTYPE:-fp32}" \
    -e EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-fp32}" \
    "${mounts[@]}" "${transport[@]}" --workdir /repro --entrypoint bash "$image" \
    "/repro/trials/$trial/container_sft.sh" "$model" "$trial"
