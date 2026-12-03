#!/usr/bin/env bash
set -euo pipefail

# Fuse the bridge RMSNorm while retaining selected GDN activations.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_TE_RMSNORM=1
exec bash "$script_dir/launch-balanced-experts-retain-gdn.sh" "$@"
