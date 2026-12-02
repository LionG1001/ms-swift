#!/usr/bin/env bash
set -euo pipefail

# Schedule the shared expert while ACE transfers the routed experts' tokens.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export QWEN36_SHARED_EXPERT_OVERLAP=1
exec bash "$script_dir/launch-retained-gdn-te-rmsnorm.sh" "$@"
