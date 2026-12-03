#!/usr/bin/env bash
set -euo pipefail

# Use MATE TileLang for packed GDN forward and keep FLA backward.
# The framework stack must include the Swift packed Q/K patch.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_MATE_GDN_PREFILL=1
exec bash "$script_dir/launch-swift-packed-qk.sh" "$@"
