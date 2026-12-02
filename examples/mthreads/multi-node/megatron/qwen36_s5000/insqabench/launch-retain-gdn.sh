#!/usr/bin/env bash
set -euo pipefail

# Keep GDN activations in these layers while continuing to checkpoint their expert MLPs.
# The memory budget uses BF16 Adam moments with FP32 master weights.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_ADAM_MOMENTS=bf16
export QWEN36_SAVE_ACTIVATION_LAYERS=40 QWEN36_STAGE_RECOMPUTE_LAYERS=
export QWEN36_SAVE_GDN_LAYERS=25,26,27,29,30,31,33,34,35,37,38,39
exec bash "$script_dir/launch.sh" "$@"
