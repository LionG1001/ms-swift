#!/usr/bin/env bash
set -euo pipefail

# Use the image's FlashAttention-3 varlen entry on the packed full-attention layers.
export QWEN36_PACKED_ATTENTION_BACKEND=fa3-expanded
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/launch-mate-cache-expert-counts.sh" "$@"
