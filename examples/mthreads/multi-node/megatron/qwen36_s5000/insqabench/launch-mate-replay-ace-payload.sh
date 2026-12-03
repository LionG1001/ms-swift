#!/usr/bin/env bash
set -euo pipefail

# Keep dispatched BF16 rows for selected attention layers during activation replay.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_ACE_REPLAY=1 QWEN36_ACE_REPLAY_PAYLOAD=1
exec bash "$script_dir/launch-mate-replay-expert-tail.sh" "$@"
