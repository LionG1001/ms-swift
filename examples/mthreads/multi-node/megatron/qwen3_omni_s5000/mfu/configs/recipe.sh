# Sourced by both entry points. Default values may be overridden in the caller's environment.
recipe_defaults=(
    STEPS=10
    PROFILE=0
    S5000_PROFILE_STEP=6
    S5000_PROFILE_RANKS=0,8
    S5000_PROFILE_TABLE=0
    DEVICE_TFLOPS=500
    MICRO_BATCH=2
    GLOBAL_BATCH=512
    QWEN_CONTINUOUS_BATCH_PREFETCH=1
    QWEN_GC_MODE=freeze
    QWEN_OPTIMIZER_STATE_PAGING=1
    QWEN_NO_POINTWISE_AUTOTUNE_STAGE=1
    QWEN_MOE_RECOMPUTE_WINDOW=2
    QWEN_MOE_RECOMPUTE_LAYERS=1
    QWEN_AUDIO_CONV_CHUNK_SIZE=128
    QWEN_AUDIO_PACKED_QKV=1
    QWEN_AUDIO_STEM_CHECKPOINT=1
    QWEN_AUDIO_STEM_RECOMPUTE_LAYERS=3
    QWEN_AUDIO_STEM_NHWC=1
    QWEN_AUDIO_FIRST_GELU_NHWC=lookup
    QWEN_HEAD_EXPERT_RECOMPUTE_LAYERS=3
    QWEN_FIRST_STAGE_LAYERS=18
    QWEN_LAST_STAGE_LAYERS=30
    QWEN_CPU_PIN=1
    QWEN_ROCE_RAILS=
    QWEN_ROCE_BOOTSTRAP_IFNAME=
    QWEN_SKIP_RANK1_SYNC=1
    QWEN_EXPERT_PLACEMENT=1
    QWEN_PERMUTE_PREFIX=1
    QWEN_MATE_WGRAD=1
    QWEN_MATE_DEFER_WGRAD_ORDER=1
    QWEN_MATE_DGRAD=1
    QWEN_CROSS_ENTROPY_IMPL=te
    QWEN_WEIGHTED_SWIGLU=1
    QWEN_FLASH_DIRECT_OUTPUT=1
    QWEN_FLASH_DIRECT_BWD=1
    QWEN_MROPE=1
    QWEN_MROPE_PAIRED=1
    QWEN_MROPE_PAIRED_BLOCK=2048
    QWEN_LM_HEAD_CPU_POSITIONS=1
    QWEN_NO_COREATTN_RECOMP=1
    QWEN_NO_COREATTN_STAGE=0,1
    MCCL_SOCKET_IFNAME=bond0
)

recipe_keys=()
for setting in "${recipe_defaults[@]}"; do
    key=${setting%%=*}
    if [[ ! -v "$key" ]]; then
        printf -v "$key" '%s' "${setting#*=}"
    fi
    export "$key"
    recipe_keys+=("$key")
done
unset key setting recipe_defaults

require_roce_rails() {
    if [[ ! "$QWEN_ROCE_RAILS" =~ ^([[:alnum:]_.-]+@[[:alnum:]_.-]+,){7}[[:alnum:]_.-]+@[[:alnum:]_.-]+$ ]]; then
        printf '%s\n' 'QWEN_ROCE_RAILS requires eight local hca@interface entries in GPU order.' >&2
        return 2
    fi
}
