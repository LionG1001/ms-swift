#!/usr/bin/env bash
set -euo pipefail

# The tuned recipe already enables a chunked vocabulary head.
export QWEN36_HEAD_RETAIN_CE_STATS=1
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-packed-fa3-native.sh" "$@"
