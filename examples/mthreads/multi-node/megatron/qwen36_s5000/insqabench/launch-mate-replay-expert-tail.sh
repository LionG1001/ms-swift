#!/usr/bin/env bash
set -euo pipefail

# Elide the routed FC2 output and unpermute that feed only the replay combine.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_SKIP_REPLAY_MOE_TAIL=1
exec bash "$script_dir/launch-mate-replay-combine.sh" "$@"
