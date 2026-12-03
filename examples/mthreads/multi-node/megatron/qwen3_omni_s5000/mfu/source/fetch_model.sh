#!/usr/bin/env bash
# One-time: download the public ModelScope snapshot with per-file sha256
# verification (fetch_verified.py, the tool the 11/26 campaign used). Runs in a
# detached container named qwen-omni-fetch so the SSH session can close;
# progress goes to models/fetch.log and ends with a fetch_exit line.
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
cd "$root"
mkdir -p models
docker rm -f qwen-omni-fetch >/dev/null 2>&1 || true
docker run -d --name qwen-omni-fetch --runtime=mthreads \
    -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
    -v "$root:/repro" --workdir /repro --entrypoint bash "$image" -c \
    'python source/fetch_verified.py Qwen/Qwen3-Omni-30B-A3B-Instruct models/Qwen3-Omni-30B-A3B-Instruct --workers 8 > models/fetch.log 2>&1; echo "fetch_exit=$?" >> models/fetch.log'
docker ps --filter name=qwen-omni-fetch --format '{{.Names}} {{.Status}}'
