#!/bin/bash
# Four-node pipeline run, one stage per node, in link-speed order measured on 2026-12-08:
#   rank 0 = 10.121.32.16   rank 1 = 10.121.32.17   rank 2 = 10.121.33.23   rank 3 = 10.121.33.21
# Usage: LAYOUT=even|uneven STEPS=6 TRIAL=r241_pp4_even VARIANT=... bash run_pp4.sh <node_rank 0..3>
# The upper bound for PP4 at the current per-layer efficiency is 25.3% (ledger section 16); the
# point of these runs is how far from it the real number lands and which stage is the bottleneck.
set -u
R=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
NODE_RANK="$1"
export IN_CONTAINER=0 NNODE=4 PORT="${PORT:-30241}" MB_PER_RANK="${MB_PER_RANK:-64}" RECOMP="${RECOMP:-none}" \
       MOE_WINDOW="${MOE_WINDOW:-0}" MOE_MAX_STAGE="${MOE_MAX_STAGE:-}" TCP_RAILS="${TCP_RAILS:-}" \
       EP="${EP:-4}" LAYOUT="${LAYOUT:-even}" ROUTER_DTYPE=bf16 NO_COREATTN_RECOMP=1 VIT_CKPT="${VIT_CKPT:-1}" TCP_ASYNC=1 \
       SECCOMP=unconfined SKIP_RANK1=1 GLOO_P2P=1 FAULTHANDLER=1 P2P_TRACE=1 \
       STEPS="${STEPS:-6}" NODE_RANK="$NODE_RANK" MASTER_ADDR=10.121.32.16 \
       TRIAL="${TRIAL:?}" VARIANT="${VARIANT:-$TRIAL}" \
       QWEN_IMAGE=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
mkdir -p /tmp/launch
cd "$R" || exit 2
setsid nohup bash source/launch_pp.sh > "/tmp/launch/${TRIAL}.n${NODE_RANK}.log" 2>&1 < /dev/null &
sleep 3
echo "started $TRIAL node $NODE_RANK pid $!"
