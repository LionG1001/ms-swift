#!/usr/bin/env bash
# Run a list of trials sequentially on this node (node 0 stages each trial, node 1 waits for it).
# usage: NODE_RANK=0|1 bash run_seq.sh [spec-name ...]
set -uo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
rank="${NODE_RANK:?0|1}"
base_env=(IN_CONTAINER=0 NNODE=2 MASTER_ADDR=10.121.32.16 PORT=29911
          MB_PER_RANK=64 RECOMP=none EP=4 LAYOUT=uneven3 ROUTER_DTYPE=bf16
          NO_COREATTN_RECOMP=1 TCP_ASYNC=1 SECCOMP=unconfined SKIP_RANK1=1 GLOO_P2P=1
          QWEN_IMAGE=dockerhub.kubekey.local/his-test/training-suite:v2.2.0)

run_one() {           # name, extra env...
    local name="$1"; shift
    local -a extra=("$@")
    echo "[$(date +%T)] node$rank starting $name with ${extra[*]:-defaults}"
    cd "$root" || exit 1
    env "${base_env[@]}" "${extra[@]}" VARIANT="seq_$name" TRIAL="$name" NODE_RANK="$rank" STEPS=8 \
        bash source/launch_pp.sh > "/tmp/launch/${name}_n${rank}.log" 2>&1
    echo "[$(date +%T)] node$rank launched $name"
    local n=0
    while [[ ! -f "$root/trials/$name/node${rank}.exit" ]]; do
        sleep 10; n=$((n + 1))
        if ((n > 200)); then echo "[$(date +%T)] $name timeout"; break; fi
    done
    echo "[$(date +%T)] node$rank $name exit=$(cat "$root/trials/$name/node${rank}.exit" 2>/dev/null) steps=$(grep -ac 's5000_metrics] step=' "$root"/trials/"$name"/project/logs/*/train.node"$rank".log 2>/dev/null)"
}

for spec in "$@"; do
    case "$spec" in
        dl8)        run_one r85_dl8 DL_WORKERS=8 DL_PREFETCH=4 ;;
        vp)         run_one r86_vp LAYOUT=even 'VP_LAYOUT=Et*8|t*12|t*10|t*18L' ;;
        vp_overlap) run_one r87_vp_ov LAYOUT=even 'VP_LAYOUT=Et*8|t*12|t*10|t*18L' OVERLAP_P2P=1 ;;
        *)          echo "unknown spec $spec" >&2 ;;
    esac
done
echo "[$(date +%T)] node$rank sequence done"
