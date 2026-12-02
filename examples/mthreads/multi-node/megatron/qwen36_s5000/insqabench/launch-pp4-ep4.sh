#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' 'Usage: bash launch-pp4-ep4.sh [--dry-run] [--steps N] HOSTFILE' \
        'Runs PP4/EP4 with the 10/11/11/8 decoder split.'
    exit 0
fi

# Reproduce the uneven PP4 split with ACE and packed KKT.
QWEN36_SFT_PROFILE=pp4ep4-tail8 \
QWEN36_GLOBAL_BATCH=128 \
QWEN36_EXPERT_TRANSPORT=ace \
QWEN36_ACE_TOKEN_CAPACITY=16384 \
QWEN36_FLA_PACKED_KKT=1 \
PYTORCH_JIT=0 \
    exec bash "$script_dir/launch.sh" "$@"
