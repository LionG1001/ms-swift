#!/usr/bin/env bash
set -euo pipefail
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$package/configs/recipe.sh"
: "${TRIAL:?}" "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
[[ "$TRIAL" =~ ^[a-zA-Z0-9_-]+$ && "$NODE_RANK" =~ ^[01]$ ]]
[[ "$STEPS" =~ ^[1-9][0-9]*$ && "$PROFILE" =~ ^[01]$ && "$DEVICE_TFLOPS" =~ ^[1-9][0-9]*$ ]]
[[ "$MICRO_BATCH" =~ ^[12]$ && "$GLOBAL_BATCH" =~ ^[1-9][0-9]*$ ]] && (( GLOBAL_BATCH % (8 * MICRO_BATCH) == 0 ))
[[ "$QWEN_FIRST_STAGE_LAYERS" =~ ^[1-4]?[0-9]$ && "$QWEN_LAST_STAGE_LAYERS" =~ ^[1-4]?[0-9]$ ]] &&
    (( QWEN_FIRST_STAGE_LAYERS > 0 && QWEN_LAST_STAGE_LAYERS > 0 && QWEN_FIRST_STAGE_LAYERS + QWEN_LAST_STAGE_LAYERS == 48 ))
if [[ "$QWEN_LAST_COMPACT" == 1 ]]; then
    for option in QWEN_EP_FANOUT QWEN_SELF_ROWS QWEN_ROUTE_IPC QWEN_SKIP_EMPTY_FOLD QWEN_LM_HEAD_CPU_POSITIONS; do
        [[ "${!option}" == 1 ]] || { echo "QWEN_LAST_COMPACT requires $option" >&2; exit 2; }
    done
    [[ "$QWEN_LAST_STAGE_LAYERS" -ge 3 && "$QWEN_NO_COREATTN_RECOMP" == 1 ]] || exit 2
elif [[ "$QWEN_LAST_SPARSE_BWD" != 0 ]]; then
    echo 'Sparse last backward requires QWEN_LAST_COMPACT' >&2
    exit 2
fi
if [[ "$PROFILE" == 1 ]]; then
    [[ "$S5000_PROFILE_STEP" =~ ^[1-9][0-9]*$ ]] && (( S5000_PROFILE_STEP <= STEPS ))
fi

if [[ "$QWEN_PUSH_ROWS" != 0 && ( "$QWEN_PUSH_ROWS" != 1 || "$QWEN_SELF_ROWS" != 1 || "$QWEN_EP_FANOUT" != 1 ) ]]; then
    echo 'QWEN_PUSH_ROWS requires EP4 peer exchange and local input reads' >&2
    exit 2
fi
# Fail before starting torchrun when an override breaks a required producer/consumer pair.
requires() {
    local feature=$1 key
    shift
    if [[ ${!feature} == 1 ]]; then
        for key in "$@"; do
            [[ ${!key} == 1 ]] || { echo "$feature requires $key" >&2; exit 2; }
        done
    fi
}
requires QWEN_SLOT_BALANCE QWEN_FORWARD_SPLITS QWEN_EXPERT_PLACEMENT QWEN_EARLY_MAP QWEN_COUNTS_FIRST
requires QWEN_PROMOTE_WARMUP QWEN_SLOT_BALANCE QWEN_TE_SMALL_EXPERTS
requires QWEN_JOINT_FA QWEN_PACKED_ROTARY QWEN_ATTENTION_BHSD QWEN_FLASH_DIRECT_BWD QWEN_EP_FANOUT
requires QWEN_DOT_PACK QWEN_JOINT_FA
requires QWEN_RESIDUAL QWEN_WIDE_NORM
requires QWEN_PREPACK QWEN_ATTENTION_BHSD QWEN_MROPE_BATCH_FIRST
requires QWEN_EARLY_EVICT QWEN_OPTIMIZER_STATE_PAGING
requires QWEN_STAGED_RETURN QWEN_EARLY_EVICT QWEN_JOINT_FA
requires QWEN_EDP2_RELAY QWEN_ONE_GATHER QWEN_EP_FANOUT
requires QWEN_ROUTE_JOIN QWEN_ROUTE_IPC QWEN_SKIP_EMPTY_FOLD QWEN_EP_FANOUT
requires QWEN_FOLD_RESIDUAL QWEN_RESIDUAL QWEN_SKIP_EMPTY_FOLD QWEN_EP_FANOUT
root="${QWEN_ROOT:-/repro}"
run="$root/trials/$TRIAL"
export MODEL="${MODEL_DIR:-$root/models/Qwen3-Omni-30B-A3B-Instruct}"
fixture=${DATA_DIR:-$root/fixtures/qwen}
export DATA="$fixture/train.jsonl" DATA_MANIFEST="$fixture/manifest.json"
for path in "$MODEL/model.safetensors.index.json" "$DATA" "$DATA_MANIFEST"; do
    [[ -s "$path" ]] || { printf 'Missing input: %s\n' "$path" >&2; exit 2; }
done
# The pinned ms-swift uses WORLD for Megatron batched P2P. Let MCCL select the RDMA devices.
export MCCL_IB_DISABLE=0 NCCL_IB_DISABLE=0 NCCL_SOCKET_IFNAME="$MCCL_SOCKET_IFNAME"
settings() {
    printf '%s\n' "master_addr=$MASTER_ADDR" "master_port=$MASTER_PORT"
    printf 'model_index_sha256=%s\n' "$(sha256sum < "$MODEL/model.safetensors.index.json" | cut -d ' ' -f 1)"
    printf 'fixture_manifest_sha256=%s\n' "$(sha256sum < "$DATA_MANIFEST" | cut -d ' ' -f 1)"
    printf 'fixture_rows_sha256=%s\n' "$(sha256sum < "$DATA" | cut -d ' ' -f 1)"
    printf '%s\n' 'pipeline_p2p=ms_swift_world' "MCCL_IB_DISABLE=$MCCL_IB_DISABLE" "NCCL_IB_DISABLE=$NCCL_IB_DISABLE"
    for name in "${recipe_keys[@]}"; do
        printf '%s=%s\n' "$name" "${!name}"
    done
}
if [[ "$NODE_RANK" == 0 ]]; then
    mkdir -p "$root/trials"
    mkdir "$run"
    mkdir -p "$run/project/"{scripts,deps}
    cp -a "$package/scripts/." "$run/project/scripts/"
    cp -a "$package/deps/." "$run/project/deps/"
    settings > "$run/trial.env"
    # The atomic rename is the only readiness signal consumed by rank 1.
    (cd "$run/project" && find scripts deps -type f -print0 | sort -z | xargs -0 sha256sum) > "$run/source.sha256.pending"
    mv "$run/source.sha256.pending" "$run/source.sha256"
else
    for ((attempt=0; attempt<300; attempt++)); do
        [[ ! -f "$run/source.sha256" ]] || break
        sleep 1
    done
    [[ -f "$run/source.sha256" ]] || { printf 'Rank 0 did not stage trial %s\n' "$TRIAL" >&2; exit 2; }
    if ! cmp -s "$run/trial.env" <(settings); then
        printf 'Training settings differ between nodes for trial %s\n' "$TRIAL" >&2
        exit 2
    fi
fi
(cd "$run/project" && sha256sum -c --quiet "$run/source.sha256")

export PYTHONPATH="$run/project/deps:${AUDIO_DEPS_DIR:-/audio-deps}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Keep dataset locks on the node even when the trial directory is on NFS.
export TMPDIR="$(mktemp -d /tmp/omni-sft.XXXXXXXX)"
export HF_HOME="$TMPDIR/hf"
export MODELSCOPE_CACHE="$HF_HOME/modelscope"
case "$QWEN_EXPERT_FORWARD" in
    te) ;;
    mate)
        if [[ $QWEN_EP_FANOUT != 1 ]]; then
            echo 'MATE expert forward requires EP4 peer exchange' >&2
            exit 2
        fi ;;
    *) echo 'QWEN_EXPERT_FORWARD must be te or mate' >&2; exit 2 ;;
esac
if [[ "$QWEN_EP_FANOUT" == 1 ]]; then
    if [[ "$MICRO_BATCH" != 2 || "$QWEN_COMPACT_PERMUTATION" != 1 || "$QWEN_LOCAL_ROUTE_PACKETS" != 1 ]]; then
        echo 'QWEN_EP_FANOUT requires MBS 2 with compact permutation and local route packets' >&2
        exit 2
    fi
    if [[ "$QWEN_JOINT_FA" == 1 ]]; then
        export QWEN_MATE_DELTA_LIB="$TMPDIR/qwen-delta.so"
        /usr/local/musa/bin/mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 -DMARCH_TYPE=310 "$run/project/scripts/qwen_joint_delta.mu" -L/usr/local/musa/lib -lmusart -o "$QWEN_MATE_DELTA_LIB"
    fi
    if [[ "$QWEN_EDP2_RELAY" == 1 ]]; then
        export QWEN_EDP2_LIBRARY="$TMPDIR/edp2.so"
        /usr/local/musa/bin/mcc -O2 -std=c++17 -fPIC -shared --offload-arch=mp_31 -DMARCH_TYPE=310 "$run/project/scripts/qwen_edp2.mu" -L/usr/local/musa/lib -lmusart -o "$QWEN_EDP2_LIBRARY"
    fi
    export QWEN_EP_FANOUT_LIBRARY="$TMPDIR/ep-fanout.so"
    /usr/local/musa/bin/mcc -O2 -std=c++17 -fPIC -shared --offload-arch=mp_31 -DMARCH_TYPE=310 -DOMNI_PUSH_ROWS="$QWEN_PUSH_ROWS" \
        "$run/project/scripts/qwen_ep_fanout.mu" -L/usr/local/musa/lib -lmusart -o "$QWEN_EP_FANOUT_LIBRARY"
    if [[ "$NODE_RANK" == 1 && "$QWEN_LAST_COMPACT" == 1 ]]; then
        export LAST_EP_LIBRARY="$TMPDIR/last-fanout.so"
        /usr/local/musa/bin/mcc -O2 -std=c++17 -fPIC -shared --offload-arch=mp_31 -DMARCH_TYPE=310 -DOMNI_EP_ROWS=2048 "$run/project/scripts/qwen_ep_fanout.mu" -L/usr/local/musa/lib -lmusart -o "$LAST_EP_LIBRARY"
    fi
fi
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCH_EXTENSIONS_DIR="$TMPDIR/torch_extensions"
mkdir -p "$HF_HOME"
export NNODES=2 NPROC_PER_NODE=8 PP=2 S5000_EP=4
export RUN_ID="$TRIAL" TRAIN_ITERS="$STEPS" S5000_PROFILE="$PROFILE"
export QWEN_MICROBATCHES_PER_STEP=$(( GLOBAL_BATCH / (8 * MICRO_BATCH) ))
export SFT_QWEN_DISPATCHER=allgather EXP_AVG_DTYPE=bf16 EXP_AVG_SQ_DTYPE=bf16
read -r S5000_SEQ_LEN S5000_AUDIO_TOKENS S5000_AUDIO_FRAMES S5000_SUPERVISED_TOKENS < <(
    python - "$DATA_MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    manifest = json.load(stream)
values = [manifest[key] for key in ("seq_len", "audio_tokens", "audio_frames", "supervised_tokens")]
if any(type(value) is not int or value <= 0 for value in values) or values[0] != 8192:
    raise ValueError("Expected an 8192-token Omni fixture manifest with positive integer audio and label counts")
print(*values)
PY
)
export S5000_SEQ_LEN S5000_AUDIO_TOKENS S5000_AUDIO_FRAMES S5000_SUPERVISED_TOKENS
python - <<'PY'
import os

import torch
import torch_musa  # noqa: F401

expected = int(os.environ["NPROC_PER_NODE"])
actual = torch.musa.device_count()
if actual != expected:
    raise RuntimeError(f"Expected {expected} MUSA devices, found {actual}")
PY
exec bash "$run/project/scripts/run_train_megatron.sh"
