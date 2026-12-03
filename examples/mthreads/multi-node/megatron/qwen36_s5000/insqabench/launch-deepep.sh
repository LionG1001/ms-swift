#!/usr/bin/env bash
set -euo pipefail

# Compare standard DeepEP with the default ACE transport at the same topology and batch size.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_EXPERT_TRANSPORT=deepep
exec bash "$script_dir/launch.sh" "$@"
