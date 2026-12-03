#!/usr/bin/env bash
set -euo pipefail

# Keep MATE's chunk state only during GDN checkpoint replay.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_MATE_GDN_SAVE_STATE=1
exec bash "$script_dir/launch-retained-gdn-te-rmsnorm.sh" "$@"
