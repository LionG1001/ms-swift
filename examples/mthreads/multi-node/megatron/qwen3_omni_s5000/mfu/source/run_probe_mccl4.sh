#!/usr/bin/env bash
# Sweep MCCL algorithm / protocol / channel / buffer knobs with the 4-rank probe.
# Each combination runs in its own torchrun (MCCL reads env at init) under a
# timeout; failures are recorded, not fatal. Singular MCCL_ALGO/MCCL_PROTO are
# avoided: they SIGSEGV on this image (11/26 notes); plural numeric forms are read.
set -u
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
out="$root/collect/probe_mccl4"; mkdir -p "$out"
run_one() {  # label, extra env...
    local label=$1; shift
    local envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
    timeout 150 docker run --rm --runtime=mthreads --network=host --shm-size=16g --ulimit memlock=-1 \
        -e MTHREADS_VISIBLE_DEVICES=0,1,2,3 -e MUSA_VISIBLE_DEVICES=0,1,2,3 -e MCCL_SOCKET_IFNAME=bond0 -e NCCL_SOCKET_IFNAME=bond0 \
        -e TORCH_MCCL_AVOID_RECORD_STREAMS=1 -e OMP_NUM_THREADS=2 "${envs[@]}" -v "$root:/repro" -w /repro \
        --entrypoint bash "$image" -c 'stdbuf -oL -eL torchrun --master_port 29794 --nproc_per_node=4 source/probe_mccl4.py' \
        > "$out/$label.log" 2>&1
    local rc=$?
    local line; line=$(grep -a PROBE_RESULT "$out/$label.log" | head -1 | sed 's/^PROBE_RESULT //')
    if [ -n "$line" ]; then echo "$label rc=$rc $line"; else echo "$label rc=$rc FAILED $(grep -a -m1 -e Segmentation -e 'signal' -e Error -e Traceback "$out/$label.log" | grep -v 'Error loading' | cut -c1-120)"; fi
}
run_one default
run_one protos_ll      MCCL_PROTOS=0
run_one protos_ll128   MCCL_PROTOS=1
run_one protos_simple  MCCL_PROTOS=2
run_one algos_tree     MCCL_ALGOS=0
run_one algos_ring     MCCL_ALGOS=1
run_one nch4           MCCL_MAX_NCHANNELS=4
run_one nch32          MCCL_MAX_NCHANNELS=32
run_one buff4m         MCCL_BUFFSIZE=4194304
run_one buff64m        MCCL_BUFFSIZE=67108864
run_one tree_ll128     MCCL_ALGOS=0 MCCL_PROTOS=1
