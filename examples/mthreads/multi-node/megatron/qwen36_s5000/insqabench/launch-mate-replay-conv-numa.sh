#!/usr/bin/env bash
set -euo pipefail

# Keep each worker's CPU threads on the NUMA node reported for its MUSA device.
export QWEN36_LOCAL_NUMA=1
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-replay-conv-adjoint.sh" "$@"
