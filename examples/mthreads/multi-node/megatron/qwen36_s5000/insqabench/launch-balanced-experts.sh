#!/usr/bin/env bash
set -euo pipefail

# Place the same 256 logical experts across the eight local ranks for better balance.
# This benchmark starts from the original pretrained weights and does not export checkpoints.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_INSQA_BALANCE_EXPERTS=1
exec bash "$script_dir/launch-swift-mate-prefill.sh" "$@"
