#!/usr/bin/env bash
set -euo pipefail

# Experimental: store both Adam moments in BF16 while retaining FP32 master weights.
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_ADAM_MOMENTS=bf16
exec bash "$here/launch.sh" "$@"
