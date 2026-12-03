#!/usr/bin/env bash
set -euo pipefail

# Use a single expert placement fitted to both node-local EP8 groups.
export QWEN36_INSQA_EXPERT_LAYOUT=paired-peer
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-replay-conv-numa.sh" "$@"
