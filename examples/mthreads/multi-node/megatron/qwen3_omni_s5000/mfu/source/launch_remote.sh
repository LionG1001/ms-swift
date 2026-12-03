#!/usr/bin/env bash
# Stage and launch one isolated Qwen SFT trial on the current host.
#
# Adapted from 项目共享/20261127/optimization_evidence/launch_remote.sh for the
# 2026-12-01 reproduction on the 10.121.3x.x cluster: no campaign cutoff, no
# hardcoded host names, image tag as cached on these nodes. Variant staging is
# unchanged so the staged scripts match the 11/27 trials byte for byte:
#   nooverlap        -> qwenopt_1127_nooverlap_a1 (baseline, both overlaps off)
#   param            -> qwenopt_1127_param_b1 (parameter All-Gather overlap on)
#   fusedperm_param  -> qwenopt_1127_fusedperm_param_c1/c2 (fastest candidate)
set -euo pipefail
root="${QWEN_ROOT:-/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201}"
image="${QWEN_IMAGE:-registry.mthreads.com/mcconline/training-suite:v2.2.2}"   # 四季青: harbor.mthreads.com:4433/his-test/training-suite:v2.2.2
src="${QWEN_SRC:-$root/source}"
# IN_CONTAINER=1: packaged image mode (see /opt/qwen-omni-mfu/launch.sh)
cd "$root"
if [[ "${IN_CONTAINER:-0}" != 1 ]]; then
    if [[ -n "${QWEN_IMAGE_ID:-}" ]]; then test "$(docker image inspect --format '{{.Id}}' "$image")" = "$QWEN_IMAGE_ID"; fi   # optional pin
fi
previous="${QWEN_BASE:-trials/base}"
: "${TRIAL:?}" "${VARIANT:?}"
STEPS="${STEPS:-10}"; PROFILE="${PROFILE:-0}"; PORT="${PORT:-29621}"
[[ "$TRIAL" =~ ^[a-zA-Z0-9_-]+$ ]]
dir=trials/$TRIAL
test ! -e "$dir"
mkdir "$dir" "$dir/project"
cp -a "$previous/scripts" "$dir/project/"
cp "$src"/start_sft_node.sh "$src"/container_sft.sh "$dir/"
# SECCOMP=unconfined: drop Docker's default seccomp filter (on this kernel/runc it forces
# the Speculative Store Bypass mitigation inside the container while the host has it off;
# -2.7%..-4.1% step time on the 2-node pipeline, r49/r61).
if [[ "${SECCOMP:-default}" == unconfined ]]; then
    sed -i 's/^timeout --signal=INT --kill-after=30s 2400s docker run --rm \\$/timeout --signal=INT --kill-after=30s 2400s docker run --rm --security-opt seccomp=unconfined \\/' "$dir/start_sft_node.sh"
    grep -q "seccomp=unconfined" "$dir/start_sft_node.sh" || { echo "SECCOMP sed did not apply" >&2; exit 2; }
fi
case "$VARIANT" in
    nooverlap) ;;
    param) sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$dir/project/scripts/run_train_megatron.sh" ;;
    fusedperm_param)
        cp "$src"/qwen_opt_permute_reuse.py "$dir/project/scripts/qwen_permute_reuse.py"
        sed -i '/patch_megatron_logits.install()/a\    from qwen_permute_reuse import install\n    install(fused=True)' "$dir/project/scripts/sft_main.py"
        sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$dir/project/scripts/run_train_megatron.sh"
        ;;
    bucket|bucket40m)
        # Candidate (fusedperm_param) + finite DDP buckets for the parameter All-Gather
        # prefetch; gradient ReduceScatter stays synchronous. 160M elements ~ one layer.
        cp "$src"/qwen_opt_permute_reuse.py "$dir/project/scripts/qwen_permute_reuse.py"
        cp "$src"/qwen_ddp_buckets.py "$dir/project/scripts/qwen_ddp_buckets.py"
        sed -i '/patch_megatron_logits.install()/a\    from qwen_permute_reuse import install\n    install(fused=True)\n    from qwen_ddp_buckets import install as install_ddp_buckets\n    install_ddp_buckets()' "$dir/project/scripts/sft_main.py"
        sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$dir/project/scripts/run_train_megatron.sh"
        size=160000000; [[ "$VARIANT" == bucket40m ]] && size=40000000
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_DDP_BUCKET_SIZE=$size/" "$dir/project/scripts/run_train_megatron.sh"
        ;;
    aceparam|aceparamgrad|aceparam2|aceparamgrad2|aceparamgrad2_b320|aceparamgrad2_b80|aceparamgrad2_gcopy|aceparamgrad2_gc)
        # Candidate + 160M buckets + copy-engine parameter all-gather for the 2-rank
        # expert-DP groups (shader MCCL cannot overlap persistent GEMMs here).
        # aceparamgrad additionally routes the gradient reduce-scatter through the
        # copy engine and needs --overlap_grad_reduce true for backward-time dispatch.
        # The *2 names mark trials staged after qwen_ace_sync.py was changed to move
        # only the peer's half (the staged copy is in source.sha256 either way).
        # *_gcopy adds qwen_grad_copy.py (copy_ instead of add_ in the DDP grad hook).
        cp "$src"/qwen_opt_permute_reuse.py "$dir/project/scripts/qwen_permute_reuse.py"
        cp "$src"/qwen_ddp_buckets.py "$dir/project/scripts/qwen_ddp_buckets.py"
        cp "$src"/qwen_ace_sync.py "$dir/project/scripts/qwen_ace_sync.py"
        sed -i '/patch_megatron_logits.install()/a\    from qwen_permute_reuse import install\n    install(fused=True)\n    from qwen_ddp_buckets import install as install_ddp_buckets\n    install_ddp_buckets()\n    from qwen_ace_sync import install as install_ace_sync\n    install_ace_sync()' "$dir/project/scripts/sft_main.py"
        sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$dir/project/scripts/run_train_megatron.sh"
        grad=0; [[ "$VARIANT" == *grad* ]] && grad=1
        bsize=160000000; [[ "$VARIANT" == *_b320 ]] && bsize=320000000; [[ "$VARIANT" == *_b80 ]] && bsize=80000000
        gcopy=0; [[ "$VARIANT" == *_gcopy ]] && gcopy=1
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_DDP_BUCKET_SIZE=$bsize\nexport QWEN_ACE_GRAD=$grad\nexport QWEN_GRAD_COPY=$gcopy/" "$dir/project/scripts/run_train_megatron.sh"
        [[ "$VARIANT" == *grad* ]] && sed -i 's/--overlap_grad_reduce false/--overlap_grad_reduce true/' "$dir/project/scripts/run_train_megatron.sh"
        if [[ "$VARIANT" == *_gcopy ]]; then
            cp "$src"/qwen_grad_copy.py "$dir/project/scripts/qwen_grad_copy.py"
            sed -i 's/^    install_ace_sync()$/    install_ace_sync()\n    from qwen_grad_copy import install as install_grad_copy\n    install_grad_copy()/' "$dir/project/scripts/sft_main.py"
        fi
        if [[ "$VARIANT" == *_gc ]]; then
            # Disable Python's cyclic GC during training; collect every 100 steps
            # (outside the 10-step window). Tests whether GC pauses cause the
            # sub-2 ms GPU gaps seen in the trace.
            sed -i 's/^  --logging_steps 1 \\$/  --logging_steps 1 \\\n  --manual_gc true \\\n  --manual_gc_steps 100 \\/' "$dir/project/scripts/run_train_megatron.sh"
        fi
        ;;
    *) echo "Unknown variant $VARIANT" >&2; exit 2 ;;
esac
dispatcher=allgather
find "$dir/project" -type f -print0 | sort -z | xargs -0 sha256sum > "$dir/source.sha256"
printf 'model=qwen\nvariant=%s\nhost=%s\nimage=%s\nsteps=%s\nprofile=%s\nport=%s\nstaged_at=%s\n' \
    "$VARIANT" "$(hostname -s)" "$image" "$STEPS" "$PROFILE" "$PORT" "$(date -Is)" > "$dir/trial.env"
if command -v mthreads-gmi >/dev/null 2>&1; then
mthreads-gmi > "$dir/before_launch.gmi"
if awk '/Processes:/{p=1} p&&$1~/^[0-7]$/&&$2~/^[0-9]+$/{print; b=1} END{exit !b}' "$dir/before_launch.gmi"; then
    printf 'GPU processes are present for %s. Staged only.\n' "$TRIAL" >&2
    exit 4
fi
fi
# setsid detaches the launcher from this SSH session: twice on 10.121.32.20 the
# launcher died before installing its EXIT trap (zero-byte node0.log, no exit
# file) when the session closed right after the launch. The sleep lets it get
# past the shard check before the channel goes away.
run_env=( SFT_QWEN_DISPATCHER="$dispatcher" EXP_AVG_DTYPE=bf16 EXP_AVG_SQ_DTYPE=bf16 TRIAL_STEPS="$STEPS" S5000_PROFILE="$PROFILE" )
if [[ "${IN_CONTAINER:-0}" == 1 ]]; then
    exec env "${run_env[@]}" NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="$PORT" \
        MCCL_SOCKET_IFNAME="${MCCL_SOCKET_IFNAME:-bond0}" NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}" \
        bash "$dir/container_sft.sh" qwen "$TRIAL"
fi
setsid nohup env "${run_env[@]}" \
    bash "$dir/start_sft_node.sh" qwen "$TRIAL" 0 0,1,2,3,4,5,6,7 "$image" 127.0.0.1 "$PORT" > "$dir/node0.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$dir/node0.pid"
sleep 3
printf 'started %s on %s PID %s\n' "$TRIAL" "$(hostname -s)" "$!"
