#!/usr/bin/env bash
set -euo pipefail

# Diagnose Q/K grouping while preserving the framework's complete packed GDN forward.
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_FLA_GROUPED_GDN=probe_qk
exec bash "$here/launch.sh" "$@"
