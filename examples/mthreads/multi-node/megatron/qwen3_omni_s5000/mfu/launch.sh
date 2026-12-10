#!/usr/bin/env bash
set -euo pipefail
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$package/configs/recipe.sh"
: "${TRIAL:?}" "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
[[ "$TRIAL" =~ ^[a-zA-Z0-9_-]+$ && "$NODE_RANK" =~ ^[01]$ ]]
if [[ ! "$MASTER_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( MASTER_PORT > 65200 )); then
    printf '%s\n' 'Expected MASTER_PORT in 1..65200.' >&2
    exit 2
fi
require_roce_rails
[[ "$STEPS" =~ ^[1-9][0-9]*$ && "$PROFILE" =~ ^[01]$ && "$DEVICE_TFLOPS" =~ ^[1-9][0-9]*$ ]]
[[ "$MICRO_BATCH" =~ ^[12]$ && "$GLOBAL_BATCH" =~ ^[1-9][0-9]*$ ]] && (( GLOBAL_BATCH % (8 * MICRO_BATCH) == 0 ))
[[ "$QWEN_FIRST_STAGE_LAYERS" =~ ^[1-4]?[0-9]$ && "$QWEN_LAST_STAGE_LAYERS" =~ ^[1-4]?[0-9]$ ]] &&
    (( QWEN_FIRST_STAGE_LAYERS > 0 && QWEN_LAST_STAGE_LAYERS > 0 && QWEN_FIRST_STAGE_LAYERS + QWEN_LAST_STAGE_LAYERS == 48 ))
if [[ "$PROFILE" == 1 ]]; then
    [[ "$S5000_PROFILE_STEP" =~ ^[1-9][0-9]*$ ]] && (( S5000_PROFILE_STEP <= STEPS ))
fi

root="${QWEN_ROOT:-/repro}"
run="$root/trials/$TRIAL"
export MODEL="$root/models/Qwen3-Omni-30B-A3B-Instruct"
export DATA="$root/fixtures/qwen/train.jsonl" DATA_MANIFEST="$root/fixtures/qwen/manifest.json"
for path in "$MODEL/model.safetensors.index.json" "$DATA" "$DATA_MANIFEST"; do
    [[ -s "$path" ]] || { printf 'Missing input: %s\n' "$path" >&2; exit 2; }
done
settings() {
    printf '%s\n' "master_addr=$MASTER_ADDR" "master_port=$MASTER_PORT"
    printf 'model_index_sha256=%s\n' "$(sha256sum < "$MODEL/model.safetensors.index.json" | cut -d ' ' -f 1)"
    printf 'fixture_manifest_sha256=%s\n' "$(sha256sum < "$DATA_MANIFEST" | cut -d ' ' -f 1)"
    printf 'fixture_rows_sha256=%s\n' "$(sha256sum < "$DATA" | cut -d ' ' -f 1)"
    printf '%s\n' 'pipeline_transport=roce'
    for name in "${recipe_keys[@]}"; do
        case "$name" in
            MCCL_SOCKET_IFNAME|QWEN_ROCE_BOOTSTRAP_IFNAME|QWEN_ROCE_RAILS) continue ;;
        esac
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

export PYTHONPATH="$run/project/deps:/audio-deps:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$run/cache/node$NODE_RANK"
export MODELSCOPE_CACHE="$HF_HOME/modelscope"
export TMPDIR="$(mktemp -d /tmp/omni-sft.XXXXXXXX)"
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCH_EXTENSIONS_DIR="$TMPDIR/torch_extensions"
mkdir -p "$HF_HOME"
export NNODES=2 NPROC_PER_NODE=8 PP=2 S5000_EP=4
export RUN_ID="$TRIAL" TRAIN_ITERS="$STEPS" S5000_PROFILE="$PROFILE"
export QWEN_MICROBATCHES_PER_STEP=$(( GLOBAL_BATCH / (8 * MICRO_BATCH) ))
export SFT_QWEN_DISPATCHER=allgather EXP_AVG_DTYPE=bf16 EXP_AVG_SQ_DTYPE=bf16
# Only the separate two-rank PP workers enable IB. The large training
# communicator uses the verified intra-node MCCL configuration.
export MCCL_IB_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME="$MCCL_SOCKET_IFNAME"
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
