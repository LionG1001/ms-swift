#!/usr/bin/env bash
set -euo pipefail

# Fuse Qwen RMSNorm with FLA in the single-buffer ACE overlap recipe.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_FLA_RMSNORM=1 QWEN36_TE_RMSNORM=0
exec bash "$script_dir/launch-packed-ep-staging-overlap.sh" "$@"
