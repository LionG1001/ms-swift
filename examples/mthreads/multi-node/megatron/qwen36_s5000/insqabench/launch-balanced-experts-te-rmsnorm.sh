#!/usr/bin/env bash
set -euo pipefail

# Use fused zero-centered RMSNorm and BF16 Adam moments with the serial ACE schedule.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_TE_RMSNORM=1 QWEN36_ADAM_MOMENTS=bf16
exec bash "$script_dir/launch-balanced-experts-triton-backward.sh" "$@"
