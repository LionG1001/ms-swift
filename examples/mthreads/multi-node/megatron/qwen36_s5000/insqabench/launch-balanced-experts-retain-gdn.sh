#!/usr/bin/env bash
set -euo pipefail

# Combine balanced experts and tuned GDN kernels with selective activation retention.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_INSQA_BALANCE_EXPERTS=1 QWEN36_FLA_GROUPED_GDN=swift_packed
export QWEN36_MATE_GDN_PREFILL=1 QWEN36_FLA_GDN_BWD_TUNE=1
exec bash "$script_dir/launch-retain-gdn.sh" "$@"
