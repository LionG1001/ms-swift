#!/usr/bin/env bash
set -euo pipefail

# Use the two-pass Triton short-convolution backward on the supported packed BF16 shape.
export QWEN36_FLA_CONV_ADJOINT=1
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-replay-ace-payload.sh" "$@"
