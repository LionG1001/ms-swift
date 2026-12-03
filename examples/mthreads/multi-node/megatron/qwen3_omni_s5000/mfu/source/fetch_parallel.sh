#!/usr/bin/env bash
# Launch the chunked parallel fetch on this host as a detached container.
# Usage: SLOT=0 bash fetch_parallel.sh   (SLOTS defaults to 4; one slot per node)
# Every slot writes into the same NFS directory but a disjoint set of files.
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
: "${SLOT:?}"
SLOTS="${SLOTS:-4}"
cd "$root"
name="qwen-omni-fetch-s$SLOT"
docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" \
    -v "$root:/repro" --workdir /repro --entrypoint bash "$image" -c \
    "python3 source/fetch_shards.py models/Qwen3-Omni-30B-A3B-Instruct --slot $SLOT --slots $SLOTS > models/fetch_slot$SLOT.log 2>&1; echo \"exit=\$?\" >> models/fetch_slot$SLOT.log"
docker ps --filter name="$name" --format '{{.Names}} {{.Status}}'
