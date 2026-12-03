#!/usr/bin/env bash
# Executed by the MUSA training-suite container with the shared project mounted.
set -euo pipefail

model=$1
trial=$2
root=/repro
run="$root/trials/$trial"
export PYTHONPATH="${QWEN_DEPS:-$root/deps}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$run/cache/node$NODE_RANK"
export TMPDIR="/tmp/musa-sft-$trial"
export DEVICE_TFLOPS=460
export S5000_PROFILE="${S5000_PROFILE:-1}"
mkdir -p "$TMPDIR" "$HF_HOME"

python - <<'PY'
import os
import torch
import torch_musa

expected = int(os.environ["NPROC_PER_NODE"])
actual = torch.musa.device_count()
print("MUSA devices", actual, "expected", expected, flush=True)
if actual != expected:
    raise RuntimeError(f"Expected {expected} MUSA devices, found {actual}")
PY

cd "$run/project"
case "$model" in
    glm)
        export MODEL="${GLM_MODEL_PATH:-$root/models/GLM-4.7-Flash}"
        export NPROC="$NPROC_PER_NODE"
        export PER_DEVICE_BATCH="${GLM_BATCH:-1}"
        export MAX_STEPS="${TRIAL_STEPS:-10}"
        export ACTUAL_SEQ="${GLM_SEQ_LEN:-8203}"
        case "${GLM_DS_CONFIG:-zero3}" in
            zero3) export DEEPSPEED_CONFIG=zero3 ;;
            overlap_5e7) export DEEPSPEED_CONFIG="$run/project/config/zero3_overlap_5e7.json" ;;
            subgroups) export DEEPSPEED_CONFIG="$run/project/config/zero3_subgroups.json" ;;
            *) echo "Unsupported GLM_DS_CONFIG" >&2; exit 2 ;;
        esac
        exec bash scripts/run_train_ds_zero3.sh
        ;;
    qwen)
        export MODEL="$root/models/Qwen3-Omni-30B-A3B-Instruct"
        export DATA="$root/fixtures/qwen/train.jsonl"
        export DATA_MANIFEST="$root/fixtures/qwen/manifest.json"
        export RUN_ID="$trial"
        export NNODES=1
        export S5000_EP=4
        export S5000_SEQ_PER_GPU=1
        export TRAIN_ITERS="${TRIAL_STEPS:-10}"
        read -r S5000_SEQ_LEN S5000_AUDIO_TOKENS S5000_AUDIO_FRAMES S5000_SUPERVISED_TOKENS < <(
            python - "$DATA_MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    data = json.load(handle)
print(data["seq_len"],data["audio_tokens"],data["audio_frames"],data["supervised_tokens"])
PY
        )
        export S5000_SEQ_LEN S5000_AUDIO_TOKENS S5000_AUDIO_FRAMES S5000_SUPERVISED_TOKENS
        if [[ "$NPROC_PER_NODE" != 8 ]]; then
            echo "Expected 8 GPUs on the single node" >&2
            exit 2
        fi
        exec bash scripts/run_train_megatron.sh
        ;;
    *)
        echo "Unknown model $model" >&2
        exit 2
        ;;
esac
