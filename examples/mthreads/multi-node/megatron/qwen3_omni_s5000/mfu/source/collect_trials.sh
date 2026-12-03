#!/usr/bin/env bash
# Pack finished trials on this host for retrieval, skipping the HF cache.
# Usage: bash collect_trials.sh <trial> [<trial> ...]
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
mkdir -p "$root/collect"
cd "$root/trials"
for t in "$@"; do
    if [ ! -f "$t/node0.exit" ]; then echo "skip $t (no node0.exit yet)"; continue; fi
    tar -czf "$root/collect/$t.tar.gz" --exclude='project/cache' "$t"
    sha256sum "$root/collect/$t.tar.gz"
done
