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
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
cd "$root"
test "$(docker image inspect --format '{{.Id}}' "$image")" = sha256:01bdabb0856a0876bbabbbf8f8de4aeba98cbc2179e5ce892c4466a5b6ceedd3
previous=trials/base
: "${TRIAL:?}" "${VARIANT:?}"
STEPS="${STEPS:-10}"; PROFILE="${PROFILE:-0}"; PORT="${PORT:-29621}"
[[ "$TRIAL" =~ ^[a-zA-Z0-9_-]+$ ]]
dir=trials/$TRIAL
test ! -e "$dir"
mkdir "$dir" "$dir/project"
cp -a "$previous/scripts" "$dir/project/"
cp source/start_sft_node.sh source/container_sft.sh "$dir/"
case "$VARIANT" in
    nooverlap) ;;
    param) sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$dir/project/scripts/run_train_megatron.sh" ;;
    fusedperm_param)
        cp source/qwen_opt_permute_reuse.py "$dir/project/scripts/qwen_permute_reuse.py"
        sed -i '/patch_megatron_logits.install()/a\    from qwen_permute_reuse import install\n    install(fused=True)' "$dir/project/scripts/sft_main.py"
        sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$dir/project/scripts/run_train_megatron.sh"
        ;;
    *) echo "Unknown variant $VARIANT" >&2; exit 2 ;;
esac
dispatcher=allgather
find "$dir/project" -type f -print0 | sort -z | xargs -0 sha256sum > "$dir/source.sha256"
printf 'model=qwen\nvariant=%s\nhost=%s\nimage=%s\nsteps=%s\nprofile=%s\nport=%s\nstaged_at=%s\n' \
    "$VARIANT" "$(hostname -s)" "$image" "$STEPS" "$PROFILE" "$PORT" "$(date -Is)" > "$dir/trial.env"
mthreads-gmi > "$dir/before_launch.gmi"
if awk '/Processes:/{p=1} p&&$1~/^[0-7]$/&&$2~/^[0-9]+$/{print; b=1} END{exit !b}' "$dir/before_launch.gmi"; then
    printf 'GPU processes are present for %s. Staged only.\n' "$TRIAL" >&2
    exit 4
fi
env SFT_QWEN_DISPATCHER="$dispatcher" EXP_AVG_DTYPE=bf16 EXP_AVG_SQ_DTYPE=bf16 TRIAL_STEPS="$STEPS" S5000_PROFILE="$PROFILE" \
    nohup bash "$dir/start_sft_node.sh" qwen "$TRIAL" 0 0,1,2,3,4,5,6,7 "$image" 127.0.0.1 "$PORT" > "$dir/node0.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$dir/node0.pid"
printf 'started %s on %s PID %s\n' "$TRIAL" "$(hostname -s)" "$!"
