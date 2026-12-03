#!/usr/bin/env bash
set -euo pipefail

# Reuse device-side expert row counts across MATE projections and gradients.
export QWEN36_MATE_CACHE_EXPERT_COUNTS=1
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-paired-expert-layout.sh" "$@"
