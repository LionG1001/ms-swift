#!/usr/bin/env bash
# GUIDE §2.1 step: install the hard third-party dependency into deps/ (run on a host with internet).
# Usage: bash fetch_deps.sh /path/to/mfu   (writes into <dir>/deps)
set -euo pipefail
dir="${1:?usage: fetch_deps.sh <mfu dir>}"
img="registry.mthreads.com/mcctest/training-suite:v2.2.0"   # same python (3.12) as the delivery base
mkdir -p "$dir/deps"
docker run --rm --entrypoint bash -v "$dir:/out" "$img" -c '
  pip install --disable-pip-version-check --no-cache-dir --target /out/deps "qwen-omni-utils>=0.0.9" librosa audioread pooch 2>&1 | tail -3
  ls /out/deps | grep -E "qwen_omni_utils|librosa|audioread|pooch" | head
  python3 - <<PY
import sys; sys.path.insert(0, "/out/deps")
import importlib.metadata as m
print("qwen_omni_utils", m.version("qwen_omni_utils"))
PY
'
