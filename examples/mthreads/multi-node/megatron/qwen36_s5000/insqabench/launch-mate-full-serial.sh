#!/usr/bin/env bash
set -euo pipefail

# Use MATE grouped GEMMs for the routed experts' forward and backward projections.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_MATE_WGRAD=full
exec bash "$script_dir/launch-retained-gdn-state-shared-expert.sh" "$@"
