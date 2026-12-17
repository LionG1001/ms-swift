#!/usr/bin/env bash
# Start the same named PP2 benchmark on each worker, rank 1 before rank 0.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 =~ ^--(check|pod-check|pod-run)$ ) ]] || { echo 'Usage: bash run_node.sh [--check|--pod-check|--pod-run]' >&2; exit 2; }
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --pod-* ]]; then
    export NODE_RANK=${OMPI_COMM_WORLD_RANK:?}
    [[ $NODE_RANK == 0 || $NODE_RANK == 1 ]]
fi
source "$package/configs/recipe.sh"
: "${WORK:?Set the shared work directory}" "${TRIAL:?Set a unique trial name}"
: "${MODEL_DIR:?Set the local model directory}" "${DATA_DIR:?Set the prepared fixture directory}"
: "${MASTER_ADDR:?Set the rank-0 address}" "${NODE_RANK:?Set 0 or 1}" "${IMAGE:?Set the prepared training image}"
port=${PORT:-29870}
limit=${RUN_TIMEOUT_SECONDS:-2400}
[[ "$TRIAL" =~ ^[a-zA-Z0-9_-]+$ && "$NODE_RANK" =~ ^[01]$ ]]
[[ "$MASTER_ADDR" =~ ^[a-zA-Z0-9.-]+$ && "$MASTER_ADDR" != 127.* && "$MASTER_ADDR" != localhost ]]
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$limit" =~ ^[1-9][0-9]*$ ]] && (( port <= 65535 ))
if [[ ${1:-} == --pod-run ]]; then
    export QWEN_ROOT="$WORK" MASTER_PORT="$port"
    # The training launcher creates its own distributed world.
    for key in ${!OMPI_@} ${!PMIX_@} ${!PRTE_@}; do unset "$key"; done
    exec bash "$package/launch.sh"
fi
for path in "$WORK" "$MODEL_DIR" "$DATA_DIR"; do
    [[ "$path" == /* && -d "$path" && "$path" != *:* ]] || {
        printf 'Expected an existing absolute mount path: %s\n' "$path" >&2
        exit 2
    }
done
[[ ! -e "$WORK/trials/$TRIAL" ]] || { printf 'Trial already exists: %s\n' "$TRIAL" >&2; exit 2; }
[[ -s "$MODEL_DIR/model.safetensors.index.json" && -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/manifest.json" ]]
if ! mthreads-gmi | awk '
    $1 ~ /^[0-7]$/ && $2 == "MTT" && $3 == "S5000" && $NF ~ /^0MiB\(/ { idle[$1] = 1 }
    $1 ~ /^[0-7]$/ && $2 == "X10000" && /[|[:space:]]0%[[:space:]]+[0-3]MiB\(81920MiB\)[[:space:]]*$/ { idle[$1] = 1 }
    /No running processes found/ { empty = 1 }
    END { exit !(length(idle) == 8 && empty) }
'; then
    printf 'Expected eight idle S5000 devices or eight idle X10000 devices on rank %s\n' "$NODE_RANK" >&2
    exit 4
fi
listeners=$(ss -ltnH)
if awk -v port="$port" '
    { sub(/^.*:/, "", $4); current = $4 + 0 }
    current == port { busy = 1 }
    END { exit !busy }
' <<< "$listeners"; then
    printf 'Rendezvous port is already in use\n' >&2
    exit 5
fi
# Docker allocates the unique name atomically and rejects duplicate starts.
name="qwen-omni-$TRIAL-n$NODE_RANK"
extra=(--device=/dev/infiniband:/dev/infiniband)
if [[ -n "${AUDIO_DEPS_DIR:-}" ]]; then
    [[ "$AUDIO_DEPS_DIR" == /* && -d "$AUDIO_DEPS_DIR" && "$AUDIO_DEPS_DIR" != *:* ]]
    extra+=(-v "$AUDIO_DEPS_DIR:/audio-deps:ro")
fi
if [[ ${1:-} == --check || ${1:-} == --pod-check ]]; then
    if [[ $1 == --check ]]; then
        docker image inspect "$IMAGE" >/dev/null
    else
        [[ -d "$WORK/launches/$TRIAL" ]] || { echo "Missing shared trial directory on rank $NODE_RANK" >&2; exit 2; }
        command -v torchrun >/dev/null
    fi
    compgen -G '/dev/infiniband/uverbs*' >/dev/null || {
        printf 'Expected an RDMA device under /dev/infiniband.\n' >&2
        exit 2
    }
    exit 0
fi
export MASTER_ADDR NODE_RANK TRIAL
for key in "${recipe_keys[@]}"; do
    extra+=(--env "$key")
done
exec docker run --pull=never --detach --name "$name" --label "com.mthreads.omni.trial=$TRIAL" \
    --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 \
    --security-opt seccomp=unconfined --tmpfs /tmp:rw,exec,nosuid,size=4g,mode=1777 \
    --env TRIAL --env NODE_RANK --env MASTER_ADDR --env "MASTER_PORT=$port" \
    --env MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 --env MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    "${extra[@]}" -v "$WORK:/repro" \
    -v "$MODEL_DIR:/repro/models/Qwen3-Omni-30B-A3B-Instruct:ro" -v "$DATA_DIR:/repro/fixtures/qwen:ro" \
    -v "$package:/opt/qwen-omni-mfu:ro" --workdir /repro --entrypoint timeout "$IMAGE" \
    --signal=INT --kill-after=30s "$limit" bash /opt/qwen-omni-mfu/launch.sh
