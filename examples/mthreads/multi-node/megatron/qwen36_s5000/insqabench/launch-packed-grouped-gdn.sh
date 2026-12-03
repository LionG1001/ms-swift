#!/usr/bin/env bash
set -euo pipefail

# Experimental InsQABench recipe. Keep 16 Q/K heads and 32 V heads in packed FLA.
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_FLA_GROUPED_GDN=packed
exec bash "$here/launch.sh" "$@"
