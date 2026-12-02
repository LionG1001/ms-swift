#!/usr/bin/env bash
set -euo pipefail

# Add S5000-specific FLA backward tiles to the balanced expert recipe.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_FLA_GDN_BWD_TUNE=1
exec bash "$script_dir/launch-balanced-experts.sh" "$@"
