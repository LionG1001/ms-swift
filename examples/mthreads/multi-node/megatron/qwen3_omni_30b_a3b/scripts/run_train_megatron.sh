#!/usr/bin/env bash
# Qwen3-Omni-30B-A3B Megatron full SFT.
# Audio input and text output, using a fixture with 8192 packed tokens.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# One node keeps the measured recipe. Two nodes shard expert Adam across machines.
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${NPROC:-8}}"
export NPROC="$NPROC_PER_NODE"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29583}"
WORLD=$((NNODES * NPROC_PER_NODE))
MICRO_BATCH="${MICRO_BATCH:-1}"
# swift DP = world / (TP * PP * CP). One micro-batch keeps one 9216 sequence per GPU.
GLOBAL_BATCH="${GLOBAL_BATCH:-$((MICRO_BATCH * WORLD))}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MTHREADS_VISIBLE_DEVICES="${MTHREADS_VISIBLE_DEVICES:-$MUSA_VISIBLE_DEVICES}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$MUSA_VISIBLE_DEVICES}"
export ENABLE_AUDIO_OUTPUT=0
export DEVICE_TFLOPS="${DEVICE_TFLOPS:-500}"
export DEVICE_BANDWIDTH_GBPS=1600
export S5000_SEQ_LEN="${S5000_SEQ_LEN:?Required from run manifest}"
export S5000_AUDIO_TOKENS="${S5000_AUDIO_TOKENS:?Required from run manifest}"
export S5000_AUDIO_FRAMES="${S5000_AUDIO_FRAMES:?Required from run manifest}"
export S5000_TRAIN_AUDIO=1
export S5000_EP="${S5000_EP:?Required from run manifest}"
export S5000_TP=1
export S5000_PP="${PP:-1}"
# Rank order is Megatron's default tp-cp-ep-dp-pp. With EP=8 and 8 GPUs per node,
# ranks 0-7 and 8-15 are the two expert-parallel groups, one per machine.
# The extra cards are expert data parallel, so fp32 Adam state is split across nodes.
# micro=2 reached about 10% MFU but the MoE permute buffer OOMs by step 6 (peak ~71 GiB).
export S5000_RECOMPUTE=selective
export S5000_N_GPU="$NPROC_PER_NODE"
export S5000_NNODES="$NNODES"
if [[ "$NNODES" -gt 1 ]]; then
  export S5000_MOMENTUM="${EXP_AVG_DTYPE:-bf16}"
  EXP_AVG_DTYPE="${EXP_AVG_DTYPE:-bf16}"
  EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-bf16}"
  TAG="mcore-${NNODES}node-ep${S5000_EP}-dp${WORLD}-${EXP_AVG_DTYPE}-s${S5000_SEQ_LEN}"
else
  export S5000_MOMENTUM="${EXP_AVG_DTYPE:-bf16}"
  EXP_AVG_DTYPE="${EXP_AVG_DTYPE:-bf16}"
  EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-bf16}"
  TAG="mcore-ep${S5000_EP}-mb${MICRO_BATCH}-s${S5000_SEQ_LEN}"
fi
if [[ "$NNODES" -gt 1 ]]; then
  if [[ -z "${RUN_ID:-}" ]]; then
    echo "Two nodes need the same RUN_ID on every machine, e.g. RUN_ID=\$(date +%Y%m%d-%H%M%S)" >&2
    exit 1
  fi
  if [[ "$MASTER_ADDR" == "127.0.0.1" || "$MASTER_ADDR" == "localhost" ]]; then
    echo "Set MASTER_ADDR to node 0's IP. 127.0.0.1 is not reachable from the other machine." >&2
    exit 1
  fi
  if [[ "$NODE_RANK" -lt 0 || "$NODE_RANK" -ge "$NNODES" ]]; then
    echo "NODE_RANK must be in 0..$((NNODES - 1)), got ${NODE_RANK}" >&2
    exit 1
  fi
else
  RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
fi
export S5000_SKIP_SAVE=1
export MCCL_TIMEOUT="${MCCL_TIMEOUT:-3600}"
export TORCH_MCCL_AVOID_RECORD_STREAMS="${TORCH_MCCL_AVOID_RECORD_STREAMS:-1}"
export MUSA_EXECUTION_TIMEOUT="${MUSA_EXECUTION_TIMEOUT:-6400000}"
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$ROOT/scripts:${PYTHONPATH:-}"
# torchrun's pipe makes Python block-buffer stdout. A long line then sits in memory
# while the step is running, so the log file looks frozen.
export PYTHONUNBUFFERED=1

if ! python3 -c 'import importlib.metadata as m; m.version("qwen_omni_utils")'; then
  echo "The image or AUDIO_DEPS_DIR must provide qwen-omni-utils and its audio dependencies." >&2
  exit 2
fi

MODEL="${MODEL:?Set the local model directory}"
DATA="${DATA:?Set the prepared dataset path}"
DATA_MANIFEST="${DATA_MANIFEST:?Set the measured token counts}"
TRAIN_ITERS="${TRAIN_ITERS:-10}"
test -s "$DATA" && test -s "$DATA_MANIFEST"

RUN_DIR="$ROOT/results/${RUN_ID}-${TAG}"
LOG_DIR="$ROOT/logs/${RUN_ID}-${TAG}"
OUT_DIR="$ROOT/outputs/${RUN_ID}-${TAG}"
mkdir -p "$RUN_DIR" "$LOG_DIR" "$OUT_DIR"
export S5000_METRICS_DIR="$RUN_DIR"
if [[ "$NODE_RANK" == 0 ]]; then cp "$DATA_MANIFEST" "$RUN_DIR/manifest.json"; fi

if [[ "$NNODES" -gt 1 ]]; then
  LOG_FILE="$LOG_DIR/train.node${NODE_RANK}.log"
else
  LOG_FILE="$LOG_DIR/train.log"
fi
echo "log: $LOG_FILE"
if [[ "${S5000_PROFILE:-0}" == "1" ]]; then
  echo "Profiling step ${S5000_PROFILE_STEP:-4}, ranks ${S5000_PROFILE_RANKS:-local rank 0 on each node} -> $RUN_DIR/profiler"
  echo "Use a run with profiling disabled to measure throughput and MFU."
fi
DISPATCHER_ARGS=(
  --moe_token_dispatcher_type allgather
  --moe_permute_fusion false
  --megatron_extra_kwargs '{"variable_seq_lengths":false,"overlap_dispatch_backward_with_experts_wgrad":false}'
)
GC_ARGS=()
case "${QWEN_GC_MODE:-default}" in
  default|observe|freeze) ;;
  step) GC_ARGS=(--manual_gc true --manual_gc_steps 0) ;;
  *) echo "QWEN_GC_MODE must be default, observe, freeze, or step" >&2; exit 2 ;;
esac
CROSS_ENTROPY_ARGS=()
case "${QWEN_CROSS_ENTROPY_IMPL:-native}" in
  native) ;;
  te) CROSS_ENTROPY_ARGS=(--cross_entropy_fusion_impl te) ;;
  *) echo "Invalid QWEN_CROSS_ENTROPY_IMPL: ${QWEN_CROSS_ENTROPY_IMPL}" >&2; exit 2 ;;
esac
RUNNER=(torchrun)
if command -v stdbuf >/dev/null 2>&1; then
  RUNNER=(stdbuf -oL -eL torchrun)
fi
{
echo "dist: nnodes=$NNODES node_rank=$NODE_RANK nproc_per_node=$NPROC_PER_NODE master=${MASTER_ADDR}:${MASTER_PORT} run_id=$RUN_ID world=$WORLD host=$(hostname)"
"${RUNNER[@]}" \
  --master_port "$MASTER_PORT" \
  --nproc_per_node="$NPROC_PER_NODE" \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" \
  "$ROOT/scripts/sft_main.py" \
  --model "$MODEL" \
  --dataset "$DATA" \
  --tuner_type full \
  --torch_dtype bfloat16 \
  --train_iters "$TRAIN_ITERS" \
  "${GC_ARGS[@]}" \
  --micro_batch_size "$MICRO_BATCH" \
  --global_batch_size "$GLOBAL_BATCH" \
  --expert_model_parallel_size "$S5000_EP" \
  --expert_tensor_parallel_size 1 \
  --tensor_model_parallel_size 1 \
  --pipeline_model_parallel_size "$PP" \
  --decoder_first_pipeline_num_layers "$QWEN_FIRST_STAGE_LAYERS" \
  --decoder_last_pipeline_num_layers "$QWEN_LAST_STAGE_LAYERS" \
  --context_parallel_size 1 \
  --sequence_parallel false \
  --lr 1e-5 \
  --min_lr 0 \
  --lr_warmup_fraction 0 \
  --lr_decay_iters 100 --lr_decay_style cosine \
  --weight_decay 0.01 \
  --optimizer_cpu_offload false \
  --use_precision_aware_optimizer true \
  --exp_avg_dtype "$EXP_AVG_DTYPE" \
  --exp_avg_sq_dtype "$EXP_AVG_SQ_DTYPE" \
  --main_grads_dtype bf16 \
  --overlap_grad_reduce false \
  --overlap_param_gather false \
  --max_length "$S5000_SEQ_LEN" \
  --truncation_strategy delete \
  --template_backend jinja \
  --packing false \
  --padding_free false \
  --split_dataset_ratio 0 \
  --freeze_llm false \
  --freeze_vit true \
  --freeze_aligner true \
  --trainable_parameters visual.audio_tower \
  --vit_gradient_checkpointing true \
  --recompute_granularity selective \
  --recompute_modules moe_act layernorm \
  --finetune true \
  --moe_grouped_gemm true \
  "${DISPATCHER_ARGS[@]}" \
  --moe_aux_loss_coeff 0 \
  --moe_router_dtype none \
  --cross_entropy_loss_fusion true \
  "${CROSS_ENTROPY_ARGS[@]}" \
  --attention_backend flash \
  --logging_steps 1 \
  --eval_iters 0 \
  --save_steps 1000 \
  --no_save_optim true \
  --no_save_rng true \
  --add_version false \
  --output_dir "$OUT_DIR" \
  --dataloader_num_workers 2 \
  --dataset_num_proc 4 \
  --load_from_cache_file true \
  --callbacks s5000_metrics
} >"$LOG_FILE" 2>&1

echo "done. metrics: $RUN_DIR"
