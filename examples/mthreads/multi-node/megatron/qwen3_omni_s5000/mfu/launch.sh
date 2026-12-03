#!/usr/bin/env bash
# Entry point of the packaged image (qwen-omni-mfu). run_node.sh starts the container with
# IN_CONTAINER=1, QWEN_* paths and the training knobs; this script checks the mount layout
# and hands over to the launcher, which stages the trial under $QWEN_ROOT/trials/<TRIAL>
# and execs the training entry (container_sft_pp.sh / container_sft.sh).
set -euo pipefail
opt=/opt/qwen-omni-mfu
root="${QWEN_ROOT:-/repro}"
export IN_CONTAINER=1 QWEN_ROOT="$root"
export QWEN_SRC="${QWEN_SRC:-$opt/source}" QWEN_BASE="${QWEN_BASE:-$opt/base}" QWEN_DEPS="${QWEN_DEPS:-$opt/deps}"
: "${TRIAL:?}" "${MODE:?pp|single}"
# Delivered configuration as defaults: no knobs given = the measured best setup.
if [[ "$MODE" == pp ]]; then
    export VARIANT="${VARIANT:-pp2_best}" MB_PER_RANK="${MB_PER_RANK:-64}" RECOMP="${RECOMP:-none}" EP="${EP:-4}" \
           LAYOUT="${LAYOUT:-uneven3}" ROUTER_DTYPE="${ROUTER_DTYPE:-bf16}" NO_COREATTN_RECOMP="${NO_COREATTN_RECOMP:-1}" \
           TCP_ASYNC="${TCP_ASYNC:-1}" STEPS="${STEPS:-10}"
else
    export VARIANT="${VARIANT:-aceparamgrad2}" STEPS="${STEPS:-10}"
fi
mkdir -p "$root/trials"
model_dir="${QWEN_MODEL_DIR:-$root/models/Qwen3-Omni-30B-A3B-Instruct}"
data_dir="${QWEN_DATA_DIR:-$root/fixtures/qwen}"
test -s "$model_dir/model.safetensors.index.json" || { echo "model missing: $model_dir (mount it at /repro/models/Qwen3-Omni-30B-A3B-Instruct or set QWEN_MODEL_DIR)" >&2; exit 2; }
test -s "$data_dir/manifest.json" || { echo "data missing: $data_dir/manifest.json (mount at /repro/fixtures/qwen or set QWEN_DATA_DIR)" >&2; exit 2; }
printf 'image=%s mode=%s trial=%s node=%s/%s root=%s src=%s\n' "$(cat "$opt/IMAGE_ID" 2>/dev/null || echo unknown)" \
    "$MODE" "$TRIAL" "${NODE_RANK:-0}" "${NNODE:-1}" "$root" "$QWEN_SRC"
case "$MODE" in
    pp)     exec bash "$QWEN_SRC/launch_pp.sh" ;;
    single) exec bash "$QWEN_SRC/launch_remote.sh" ;;
    *) echo "Unknown MODE $MODE (pp|single)" >&2; exit 2 ;;
esac
