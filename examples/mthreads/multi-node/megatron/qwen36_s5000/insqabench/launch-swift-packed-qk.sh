#!/usr/bin/env bash
set -euo pipefail

# Keep Swift's variable-length convolution and pass unduplicated Q/K heads to FLA.
# QWEN36_MEGATRON_STACK must point at the experimental Swift checkout for this recipe.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_FLA_GROUPED_GDN=swift_packed
exec bash "$script_dir/launch.sh" "$@"
