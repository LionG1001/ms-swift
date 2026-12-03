#!/usr/bin/env bash
set -euo pipefail

# Record tokens by expert on step 4. Use the result to diagnose imbalance.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_ROUTE_AUDIT_STEP=4
exec bash "$script_dir/launch.sh" "$@"
