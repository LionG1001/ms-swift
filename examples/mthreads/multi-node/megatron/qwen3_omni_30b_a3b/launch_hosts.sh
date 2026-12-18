#!/usr/bin/env bash
set -euo pipefail

usage() { echo 'Usage: bash launch_hosts.sh [--dry-run | --check] HOSTFILE'; }
fail() { printf '%s\n' "$*" >&2; exit 1; }

mode=run
case ${1:-} in
    --help|-h) usage; exit 0 ;;
    --dry-run|--check) mode=$1; shift ;;
esac
[[ $# == 1 && -r $1 ]] || { usage >&2; exit 2; }

package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$package/configs/hosts.sh"
# The long-run delivery uses the same two routing optimizations and step count as the validated run.
: "${STEPS:=100}" "${QWEN_COMPACT_PERMUTATION:=1}" "${QWEN_LOCAL_ROUTE_PACKETS:=1}"
# The EP4 peer exchange needs the fixed two-sample local packet layout.
if [[ ${MICRO_BATCH:-2} == 2 && $QWEN_COMPACT_PERMUTATION == 1 && $QWEN_LOCAL_ROUTE_PACKETS == 1 ]]; then
    : "${QWEN_EP_FANOUT:=1}"
fi
# Apply the combined BF16 recipe only to the measured two-stage shape.
# The worker receives ordinary recipe keys and validates them again on both hosts.
if [[ ${OMNI_BF16_DELIVERY:-1} == 1 && ${QWEN_EP_FANOUT:-0} == 1 &&
      ${MICRO_BATCH:-2} == 2 && ${GLOBAL_BATCH:-512} == 512 &&
      ${QWEN_FIRST_STAGE_LAYERS:-17} == 17 && ${QWEN_LAST_STAGE_LAYERS:-31} == 31 &&
      ${QWEN_EXPERT_FORWARD:-mate} == mate ]]; then
    : "${QWEN_AUDIO_BOUNDARIES:=1}"
    : "${QWEN_EARLY_MAP:=1}"
    : "${QWEN_MROPE_BATCH_FIRST:=1}"
    : "${QWEN_FROZEN_VISION_PLACEHOLDER:=1}"
    : "${QWEN_WIDE_NORM:=1}"
    : "${QWEN_ONE_GATHER:=1}"
    : "${QWEN_EDP2_RELAY:=1}"
    : "${QWEN_COUNTS_FIRST:=1}"
    : "${QWEN_EXPERT_FORWARD:=mate}"
    : "${QWEN_TE_SMALL_EXPERTS:=1}"
    : "${QWEN_ATTENTION_BHSD:=1}"
    : "${QWEN_PACKED_ROTARY:=1}"
    : "${QWEN_PREPACK:=1}"
    : "${QWEN_FIRST_CONV_NHWC:=1}"
    : "${QWEN_FORWARD_SPLITS:=1}"
    : "${QWEN_ROUTE_IPC:=1}"
    : "${QWEN_SELF_ROWS:=1}"
    : "${QWEN_PUSH_ROWS:=1}"
    : "${QWEN_SLOT_BALANCE:=1}"
    : "${QWEN_PROMOTE_WARMUP:=1}"
    : "${QWEN_JOINT_FA:=1}"
    : "${QWEN_DOT_PACK:=1}"
    : "${QWEN_RESIDUAL:=1}"
    : "${QWEN_EARLY_EVICT:=1}"
    : "${QWEN_STAGED_RETURN:=1}"
    : "${QWEN_ROUTE_JOIN:=1}"
    : "${QWEN_FOLD_RESIDUAL:=1}"
    : "${QWEN_EP_SUM_BLOCKS:=192}"
    : "${QWEN_SKIP_EMPTY_FOLD:=1}"
    : "${QWEN_LAST_COMPACT:=1}"
    : "${QWEN_LAST_SPARSE_BWD:=1}"
    if [[ ${QWEN_VERIFY_WARMUP:-0} == 1 ]]; then
        : "${QWEN_CHECK_SMALL_EXPERTS:=128}"
    fi
    : "${QWEN_FC2_REPLAY:=1}"
fi
source "$package/configs/recipe.sh"
remote_package=${REMOTE_PACKAGE_DIR:-$package}

hosts=()
entry='^([[:alnum:]][[:alnum:].-]*)([[:space:]]+slots=8)?$'
while IFS= read -r line || [[ -n "$line" ]]; do
    line=${line%%#*}
    read -r -a fields <<< "$line"
    (( ${#fields[@]} )) || continue
    [[ "${fields[*]}" =~ $entry ]] || fail "Expected HOST or HOST slots=8: $line"
    hosts+=("${BASH_REMATCH[1]}")
done < "$1"
[[ ${#hosts[@]} == 2 && ${hosts[0]} != "${hosts[1]}" ]] || fail 'Expected two distinct hosts.'
for host in "${hosts[@]}"; do
    case "$host" in localhost|localhost.*|127.*|0.0.0.0) fail "Expected a reachable training host: $host" ;; esac
done
for path in "$WORK" "$MODEL_DIR" "$DATA_DIR" "${AUDIO_DEPS_DIR:-$WORK}"; do
    [[ $path == /* && $path != *:* ]] || fail "Expected an absolute mount path: $path"
done
[[ $remote_package == /* && $remote_package != *:* ]] || fail "Expected an absolute package path: $remote_package"
[[ $PORT =~ ^[1-9][0-9]{0,4}$ && $RUN_TIMEOUT_SECONDS =~ ^[1-9][0-9]*$ ]] && (( PORT <= 65535 )) ||
    fail 'Expected PORT in 1..65535 and a positive RUN_TIMEOUT_SECONDS.'

master=${hosts[0]}
printf 'Rendezvous: %s:%s, P2P: ms-swift WORLD, MCCL bootstrap: %s\n' "$master" "$PORT" "$MCCL_SOCKET_IFNAME"
printf 'Image: %s\nWorker source: %s\nWork: %s\nModel: %s\nFixture: %s\n' \
    "$IMAGE" "$remote_package" "$WORK" "$MODEL_DIR" "$DATA_DIR"
printf 'Steps: %s, GBS: %s, MBS: %s, PP2 split: %s/%s, MFU denominator per GPU: %s TFLOP/s\n' \
    "$STEPS" "$GLOBAL_BATCH" "$MICRO_BATCH" "$QWEN_FIRST_STAGE_LAYERS" "$QWEN_LAST_STAGE_LAYERS" "$DEVICE_TFLOPS"
printf 'Rank 0: %s, Rank 1: %s\n' "${hosts[@]}"
[[ $mode != --dry-run ]] || exit 0

if [[ $LAUNCH_BACKEND == pod ]]; then
    # Open MPI starts one supervisor per Pod. torchrun and MCCL handle the training ranks.
    [[ $POD_SSH_PORT =~ ^[1-9][0-9]{0,4}$ ]] && (( POD_SSH_PORT <= 65535 )) || fail "Invalid Pod SSH port."
    mkdir -p "$WORK/launches"
    control=$(mktemp -d "$WORK/launches/omni-XXXXXXXX")
    trial=${control##*/}
    printf 'Launcher records: %s\nTraining records: %s/trials/%s\n' "$control" "$WORK" "$trial"
    export WORK MODEL_DIR DATA_DIR AUDIO_DEPS_DIR IMAGE PORT TRIAL="$trial" MASTER_ADDR="$master"
    printf '%s slots=1\n' "${hosts[@]}" > "$control/hostfile"
    mpi=(mpirun --stdin none --hostfile "$control/hostfile" -np 2 --map-by seq --bind-to none
         --prtemca oob_tcp_if_include "$MCCL_SOCKET_IFNAME"
         --prtemca plm_ssh_args "-p $POD_SSH_PORT -o BatchMode=yes -o StrictHostKeyChecking=yes")
    if (( EUID == 0 )); then mpi+=(--allow-run-as-root); fi
    # Forward common image paths; device visibility belongs to each Pod.
    for key in "${recipe_keys[@]}" WORK MODEL_DIR DATA_DIR AUDIO_DEPS_DIR IMAGE PORT TRIAL MASTER_ADDR \
        PATH LD_LIBRARY_PATH MUSA_HOME CPATH MPI_DIR MPICC TORCH_MUSA_ARCH_LIST MCCL_DEBUG MCCL_DEBUG_SUBSYS; do
        if [[ -v $key ]]; then mpi+=(-x "$key"); fi
    done
    "${mpi[@]}" --timeout 60 bash "$remote_package/run_node.sh" --pod-check 2>&1 | tee "$control/preflight.log"
    [[ $mode != --check ]] || exit 0
    "${mpi[@]}" --timeout "$RUN_TIMEOUT_SECONDS" bash "$remote_package/run_node.sh" --pod-run 2>&1 | tee "$control/launcher.log"
    exit 0
fi

ssh_node() {
    local rank=$1 command
    shift
    local -a login=()
    if [[ -n $SSH_USER ]]; then login=(-l "$SSH_USER"); fi
    # Pass individual arguments through the SSH login shell.
    printf -v command '%q ' "$@"
    ssh -nT -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
        "${login[@]}" -- "${hosts[rank]}" "$command"
}

remote_control=$(ssh_node 0 bash -ec 'mkdir -p -- "$1/launches"; mktemp -d "$1/launches/omni-XXXXXXXX"' bash "$WORK")
trial=${remote_control##*/}
[[ $remote_control == "$WORK/launches/"* && $trial =~ ^omni-[[:alnum:]]{8}$ ]] ||
    fail "Unexpected run directory from ${hosts[0]}: $remote_control"
mkdir -p -- "$CONTROL_DIR"
control="$CONTROL_DIR/$trial"
mkdir -- "$control"
printf 'Launcher records: %s\nTraining records: %s/trials/%s\n' "$control" "$WORK" "$trial"

(
    cd "$package"
    find scripts deps -type f -print0 | sort -z | xargs -0 sha256sum
    sha256sum run_node.sh launch.sh configs/recipe.sh
) > "$control/source.sha256"
manifest=$(cat "$control/source.sha256")

settings=("WORK=$WORK" "MODEL_DIR=$MODEL_DIR" "DATA_DIR=$DATA_DIR" "AUDIO_DEPS_DIR=$AUDIO_DEPS_DIR"
          "TRIAL=$trial" "IMAGE=$IMAGE" "MASTER_ADDR=$master" "PORT=$PORT" "RUN_TIMEOUT_SECONDS=$RUN_TIMEOUT_SECONDS")
for key in "${recipe_keys[@]}"; do
    settings+=("$key=${!key}")
done
worker() {
    local rank=$1
    shift
    ssh_node "$rank" env "${settings[@]}" "NODE_RANK=$rank" \
        bash "$remote_package/run_node.sh" "$@"
}

for rank in 0 1; do
    if ! {
        ssh_node "$rank" bash -ec 'test -d "$1"; cd -- "$2"; sha256sum -c --quiet <<< "$3"' \
            bash "$remote_control" "$remote_package" "$manifest" &&
            worker "$rank" --check
    } > "$control/check.node$rank.log" 2>&1; then
        cat "$control/check.node$rank.log" >&2
        fail "Preflight failed on ${hosts[rank]}."
    fi
done
printf 'Both nodes passed preflight.\n'
[[ $mode != --check ]] || exit 0

started=()
watchers=()
stop_workers() {
    local rank
    for rank in "${started[@]}"; do
        ssh_node "$rank" bash -ec '
            cid=$(docker ps -q --no-trunc --filter "label=com.mthreads.omni.trial=$1" --filter "name=^/qwen-omni-$1-n$2$")
            if [[ -n $cid ]]; then docker stop --time 30 "$cid"; fi
        ' bash "$trial" "$rank" > "$control/stop.node$rank.log" 2>&1 ||
            printf 'Could not confirm stop on %s. See %s/stop.node%s.log\n' "${hosts[rank]}" "$control" "$rank" >&2
    done
}
trap 'code=$?; if (( code != 0 )); then stop_workers; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Rank 1 must pass the trial-existence check before rank 0 creates the directory.
for rank in 1 0; do
    started+=("$rank")
    if ! cid=$(worker "$rank" 2> "$control/start.node$rank.log"); then
        cat "$control/start.node$rank.log" >&2
        fail "Could not start rank $rank on ${hosts[rank]}."
    fi
    [[ $cid =~ ^[0-9a-f]{64}$ ]] || fail "Invalid Docker container ID from rank $rank: $cid"
    printf '%s\n' "$cid" > "$control/node$rank.cid"
    (
        status=0
        code=$(ssh_node "$rank" docker wait "$cid") || status=$?
        if (( status == 0 )); then
            [[ $code =~ ^[0-9]{1,3}$ ]] && status=$code || status=125
        fi
        printf '%s\n' "$status" > "$control/node$rank.exit.pending"
        mv -- "$control/node$rank.exit.pending" "$control/node$rank.exit"
    ) > "$control/wait.node$rank.log" 2>&1 &
    watchers[rank]=$!
done

while :; do
    completed=0
    for rank in 0 1; do
        if [[ ! -s $control/node$rank.exit ]] && kill -0 "${watchers[rank]}" 2>/dev/null; then
            continue
        fi
        [[ -s $control/node$rank.exit ]] || fail "Lost the exit status for rank $rank. See $control."
        read -r code < "$control/node$rank.exit"
        (( code == 0 )) || fail "Rank $rank exited with status $code. See $control and $WORK/trials/$trial."
        completed=$((completed+1))
    done
    (( completed == 2 )) && break
    sleep 1
done
printf 'Both nodes exited successfully. Training records: %s/trials/%s\n' "$WORK" "$trial"
