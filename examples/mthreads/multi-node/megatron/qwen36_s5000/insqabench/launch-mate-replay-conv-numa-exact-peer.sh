#!/usr/bin/env bash
set -euo pipefail

# Apply the static EP8 placement fitted to distinct peer destinations on InsQABench routes.
export QWEN36_INSQA_EXPERT_LAYOUT=exact-peer
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-replay-conv-numa.sh" "$@"
