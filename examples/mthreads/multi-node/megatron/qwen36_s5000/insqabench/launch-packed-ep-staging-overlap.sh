#!/usr/bin/env bash
set -euo pipefail

# Enable the packed 1F1B schedule and fence reuse of ACE's registered send buffer.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_PACKED_EP_COMBINE_EVENT=1 QWEN36_PACKED_EP_REUSE_FENCE=1 QWEN36_PACKED_EP_SINGLE_BUFFER=1
export QWEN36_ADAM_MOMENTS=bf16 QWEN36_INSQA_BALANCE_EXPERTS=1 QWEN36_FLA_GROUPED_GDN=swift_packed
export QWEN36_MATE_GDN_PREFILL=1 QWEN36_FLA_GDN_BWD_TUNE=1
exec bash "$script_dir/launch-packed-ep-overlap.sh" "$@"
