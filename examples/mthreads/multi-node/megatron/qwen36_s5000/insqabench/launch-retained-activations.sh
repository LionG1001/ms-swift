#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' 'Usage: bash launch-retained-activations.sh [--dry-run] [--steps N] HOSTFILE' \
        'Runs PP1/EP8 with selected attention activations retained.'
    exit 0
fi

# Keep the shared model and transport defaults from launch.sh.
# Retain layers 32, 36 and 40, and recompute the vocabulary head in smaller chunks.
QWEN36_STAGE_RECOMPUTE_LAYERS= \
QWEN36_SAVE_ACTIVATION_LAYERS=32,36,40 \
QWEN36_HEAD_RECOMPUTE_ROWS=2048 \
    exec bash "$script_dir/launch.sh" "$@"
