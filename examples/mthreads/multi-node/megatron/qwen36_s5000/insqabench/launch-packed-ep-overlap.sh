#!/usr/bin/env bash
set -euo pipefail

# Experimental packed SFT schedule. ACE uses two staging slots for overlapping microbatches.
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_PACKED_EP_SCHEDULE=1
exec bash "$here/launch.sh" "$@"
