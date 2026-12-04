#!/usr/bin/env bash
# Host-side launcher for the packaged image (qwen-omni-mfu). Copy this one file to every node
# (or extract it from the image) and run it once per node; node 1 first, node 0 a few seconds later.
#
#   WORK=/shared/dir  MODE=pp NNODE=2 NODE_RANK=0 MASTER_ADDR=<node0 ip> PORT=29870 TRIAL=my_run \
#   MODEL_DIR=/path/Qwen3-Omni-30B-A3B-Instruct DATA_DIR=/path/fixtures/qwen \
#   bash run_node.sh
#
# WORK is mounted at /repro on every node (same path); trials are staged under WORK/trials/<TRIAL>.
# MODEL_DIR / DATA_DIR are mounted read-only unless they already live under WORK.
# Training knobs (all optional, defaults = the delivered configuration):
#   VARIANT MB_PER_RANK(64) RECOMP(none) EP(4) LAYOUT(uneven3) ROUTER_DTYPE(bf16) NO_COREATTN_RECOMP(1)
#   TCP_ASYNC(1) STEPS(10) TCP_IFNAME MCCL_IFNAME(bond0) DEVICES(0-7) PROFILE QWEN_GLOO_DEBUG
# Container: --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1
#            --security-opt seccomp=unconfined (SECCOMP=default to keep Docker's profile)
set -euo pipefail
: "${WORK:?}" "${TRIAL:?}" "${MODE:?}" "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${PORT:?}"
NNODE="${NNODE:-1}"; IMAGE="${IMAGE:-registry.mthreads.com/mcconline/training-suite:v2.2.2}"   # override with the delivered temp image (IMAGE.md section 1)
DEV="${DEVICES:-0,1,2,3,4,5,6,7}"
n=$(awk -F, '{print NF}' <<<"$DEV"); logical=$(seq -s, 0 $((n - 1)))
[[ "$WORK" = /* ]] || { echo "WORK must be absolute" >&2; exit 2; }
mounts=(-v "$WORK:/repro")
model_dir="${MODEL_DIR:-$WORK/models/Qwen3-Omni-30B-A3B-Instruct}"
data_dir="${DATA_DIR:-$WORK/fixtures/qwen}"
[[ "$model_dir" == "$WORK"/* ]] || mounts+=(-v "$model_dir:/repro/models/Qwen3-Omni-30B-A3B-Instruct:ro")
[[ "$data_dir" == "$WORK"/* ]] || mounts+=(-v "$data_dir:/repro/fixtures/qwen:ro")
seccomp=(--security-opt seccomp=unconfined); [[ "${SECCOMP:-unconfined}" == default ]] && seccomp=()
if [[ "$MODE" == pp ]]; then
    if ss -ltn "( sport = :$PORT )" | grep -q LISTEN; then echo "Rendezvous port $PORT is in use" >&2; exit 5; fi
fi
name="${NAME:-qwen-omni-$TRIAL-n$NODE_RANK}"
docker rm -f "$name" >/dev/null 2>&1 || true
exec docker run -d --name "$name" --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 "${seccomp[@]}" --entrypoint bash \
    -e MTHREADS_VISIBLE_DEVICES="$DEV" -e MUSA_VISIBLE_DEVICES="$logical" \
    -e NPROC_PER_NODE="$n" -e NODE_RANK="$NODE_RANK" -e MASTER_ADDR="$MASTER_ADDR" -e MASTER_PORT="$PORT" \
    -e MCCL_SOCKET_IFNAME="${MCCL_IFNAME:-bond0}" -e NCCL_SOCKET_IFNAME="${MCCL_IFNAME:-bond0}" \
    -e TRIAL -e MODE -e NNODE -e VARIANT -e MB_PER_RANK -e RECOMP -e EP -e LAYOUT -e ROUTER_DTYPE \
    -e NO_COREATTN_RECOMP -e NO_COREATTN_STAGE -e TCP_ASYNC -e TCP_IFNAME -e STEPS -e PROFILE -e QWEN_GLOO_DEBUG \
    "${mounts[@]}" --workdir /repro "$IMAGE" /opt/qwen-omni-mfu/launch.sh
