#!/usr/bin/env bash
set -euo pipefail

# Combine checkpoint-state reuse with the shared-expert communication overlap.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_SHARED_EXPERT_OVERLAP=1
exec bash "$script_dir/launch-retained-gdn-state.sh" "$@"
