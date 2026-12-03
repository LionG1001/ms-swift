#!/usr/bin/env bash
set -euo pipefail

# Place frequently co-selected experts together on the tuned GDN recipe.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_INSQA_EXPERT_LAYOUT=colocated
exec bash "$script_dir/launch-balanced-experts-triton-backward.sh" "$@"
