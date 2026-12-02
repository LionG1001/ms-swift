#!/usr/bin/env bash
set -euo pipefail

# Elide the expert combine output that is discarded during layer replay.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_SKIP_REPLAY_COMBINE=1
exec bash "$script_dir/launch-mate-full-serial.sh" "$@"
