#!/usr/bin/env bash
set -euo pipefail

root=${1:?project root}
run=${2:?shared run directory}
rank=${3:?node rank}
entry=${4:?benchmark Python entry point}
nodes=${QWEN36_NUM_NODES:-2}
stack=${QWEN36_MEGATRON_STACK:-/home/deepseekv4}
test "$(cat "$root/download/verify.exit")" = 0
test -f "$run/argv.txt"
if ! [[ $nodes =~ ^[1-9][0-9]*$ && $rank =~ ^(0|[1-9][0-9]*)$ && $rank -lt $nodes ]]; then
    printf 'Expected a node rank from 0 to QWEN36_NUM_NODES - 1.\n' >&2
    exit 1
fi
export QWEN36_RUN_DIR="$run"
export PYTHONPATH="$stack/ms-swift:$stack/mcore-bridge/src:$stack/Megatron-LM:$stack/megatron-lm-musa-patch:$root/deps-trl-0.24.0:$root/deps-strenum-0.4.15"
if [[ -n ${QWEN36_SWIFT_DEPS:-} ]]; then
    export PYTHONPATH="$QWEN36_SWIFT_DEPS:$PYTHONPATH"
fi
export USE_MCORE_GDN="${USE_MCORE_GDN:-0}" ACCELERATOR_BACKEND=musa NVTE_FRAMEWORK=musa
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1

status="$run/launcher.node${rank}.exit"
exec 9>>/tmp/gl-qwen36-benchmark.lock
flock -n 9 || { printf 'Another benchmark holds this Pod lock.\n' >&2; exit 1; }
test ! -e "$status"
record_exit() {
    local code=$?
    printf '%s\n' "$code" > "$status.tmp"
    mv -T -- "$status.tmp" "$status"
}
trap record_exit EXIT
hostname > "$run/hostname.node${rank}"
mthreads-gmi > "$run/gmi-before.node${rank}.log"
grep -Fq 'No running processes found' "$run/gmi-before.node${rank}.log"
if [[ ${QWEN36_LOCAL_NUMA:-0} == 1 ]]; then
    QWEN36_GPU_NUMA_MAP=$(python3 "$(dirname -- "$entry")/megatron_rank_numa.py" "$run/gmi-before.node${rank}.log")
    export QWEN36_GPU_NUMA_MAP
fi
{
    sha256sum "$entry" "$run/argv.txt" "$0"
    for repo in ms-swift Megatron-LM mcore-bridge megatron-lm-musa-patch; do
        printf '%s %s\n' "$repo" "$(git -C "$stack/$repo" rev-parse HEAD)"
    done
    printf 'USE_MCORE_GDN=%s\nQWEN36_SWIFT_DEPS=%s\nQWEN36_REQUIRE_FLA=%s\n' \
        "$USE_MCORE_GDN" "${QWEN36_SWIFT_DEPS:-}" "${QWEN36_REQUIRE_FLA:-0}"
    printf 'QWEN36_MEGATRON_STACK=%s\n' "$stack"
    printf 'MASTER_ADDR=%s\nMASTER_PORT=%s\nMCCL_SOCKET_IFNAME=%s\n' \
        "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${MCCL_SOCKET_IFNAME:-}"
    printf 'QWEN36_NUM_NODES=%s\n' "$nodes"
    printf 'PYTORCH_MUSA_ALLOC_CONF=%s\n' "$PYTORCH_MUSA_ALLOC_CONF"
    for name in MCCL_IB_HCA MCCL_IB_GID_INDEX MCCL_MIN_NCHANNELS MCCL_MAX_NCHANNELS \
        MCCL_PROTOS MCCL_ALGOS MCCL_PROTO MCCL_ALGO MCCL_BUFFSIZE MCCL_IB_TC MCCL_IB_TIMEOUT \
        MCCL_CHECK_POINTERS GLOO_SOCKET_IFNAME TORCH_MCCL_AVOID_RECORD_STREAMS \
        TORCH_COMPILE_DISABLE QWEN36_MUSA_STREAM_AUTOTUNE \
        QWEN36_PROFILE_STEP QWEN36_PROFILE_RANKS QWEN36_PROFILE_MODE QWEN36_PROFILE_EXPERT_GEMM QWEN36_PROFILE_PIPELINE_P2P \
        QWEN36_PROFILE_DEEPEP_ACE QWEN36_PROFILE_PACKED_SFT QWEN36_AUDIT_STEP \
        QWEN36_ROUTE_AUDIT_STEP QWEN36_AUDIT_EXPERT_LOAD QWEN36_EXPERT_PLACEMENT QWEN36_DISPATCH_AUDIT_STEP \
        QWEN36_ROUTE_SAMPLE_STEP QWEN36_ROUTE_SAMPLE_RANKS \
        QWEN36_FINGERPRINT_BATCH QWEN36_SINGLE_PARAM_GATHER \
        QWEN36_CHECKPOINT_ROUTING QWEN36_CHECKPOINT_ROUTING_VERIFY QWEN36_STAGE_RECOMPUTE_LAYERS \
        QWEN36_SAVE_ACTIVATION_LAYERS QWEN36_SAVE_GDN_LAYERS QWEN36_MATE_GDN_PREFILL QWEN36_MATE_GDN_SAVE_STATE QWEN36_FLA_GDN_BWD_TUNE \
        QWEN36_RANK_ORDER QWEN36_DEFER_LOSS_REPORTING QWEN36_SPARSE_SFT_HEAD QWEN36_MUSA_SDPA QWEN36_PACKED_ATTENTION_BACKEND QWEN36_MATE_WGRAD QWEN36_WEIGHTED_SWIGLU \
        QWEN36_TE_WGRAD_OVERLAP_AUDIT QWEN36_NATIVE_EP_SCHEDULE_PLAN QWEN36_PACKED_EP_SCHEDULE \
        QWEN36_PACKED_EP_COMBINE_EVENT QWEN36_PACKED_EP_REUSE_FENCE QWEN36_ADAM_MOMENTS QWEN36_DDP_GRADIENT_PRECHECK \
        QWEN36_MATE_CACHE_EXPERT_COUNTS \
        QWEN36_DEFER_P2P_SENDS QWEN36_SWIFT_IMPLICIT_CAUSAL \
        QWEN36_FLA_GATED_RMSNORM QWEN36_FLA_SHORT_CONV QWEN36_FLA_CONV_ADJOINT QWEN36_GPU_NUMA_MAP QWEN36_ELIDE_CAUSAL_MASK \
        QWEN36_TILELANG_GDN QWEN36_TILELANG_GDN_FULL_STAGES QWEN36_TILELANG_GDN_PREFIX_LAYERS \
        QWEN36_TILELANG_GDN_SPLIT_BATCH8 QWEN36_TILELANG_GROUPED_KV TILELANG_CACHE_DIR \
        QWEN36_FLA_GROUPED_GDN QWEN36_FLA_SEPARATE_KKT QWEN36_FLA_PACKED_KKT QWEN36_CAPTURE_PACKED_GDN \
        QWEN36_TILED_VOCAB_CE QWEN36_HEAD_RECOMPUTE_ROWS QWEN36_HEAD_RETAIN_CE_STATS \
        QWEN36_ACE_REPLAY QWEN36_SKIP_REPLAY_COMBINE QWEN36_SKIP_REPLAY_MOE_TAIL \
        QWEN36_ACE_REPLAY_STABLE_LAYERS QWEN36_ACE_REPLAY_DIAGNOSTIC QWEN36_ACE_REPLAY_PAYLOAD QWEN36_ACE_PAYLOAD_SAMPLE \
        MEGATRON_ACTIVATION_REPLAY_CACHE_BYTES QWEN36_TE_PERMUTATION_PREFIX QWEN36_TRAINING_MODE \
        QWEN36_DATACOMP_CAPTION QWEN36_TE_RMSNORM QWEN36_FLA_RMSNORM QWEN36_PAD_TO_MAX_LENGTH QWEN36_PAD_TO_MULTIPLE_OF QWEN36_ACE_TOKEN_CAPACITY \
        QWEN36_SAVE_CHECKPOINTS QWEN36_DATACOMP_MASKED_CE QWEN36_DATACOMP_SPARSE_HEAD QWEN36_DATACOMP_TRIM_GDN QWEN36_DATACOMP_TRIM_ATTENTION QWEN36_CPU_OPTIMIZER_GATHER \
        USE_DEEPEP_ACE DEEPEP_ACE_NUM_BUFFERS; do
        printf '%s=%s\n' "$name" "${!name-<unset>}"
    done
} > "$run/source.node${rank}.log"
mapfile -t args < "$run/argv.txt"
timeout --kill-after=30s "${BENCHMARK_TIMEOUT_SECONDS:-1800}s" \
    python3 -m torch.distributed.run --nproc-per-node=8 --nnodes="$nodes" --node-rank="$rank" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    "$entry" "${args[@]}" 2>&1 | tee "$run/train.node${rank}.log"
