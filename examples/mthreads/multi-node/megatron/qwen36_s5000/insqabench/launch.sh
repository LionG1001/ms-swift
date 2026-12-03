#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash launch.sh [--dry-run] [--steps N] HOSTFILE

Runs Qwen3.6-35B-A3B BF16 SFT on two 8-card S5000 nodes.
The recommended run uses 16K packing, PP1/EP8, MBS1, GBS128, DeepEP ACE and 20 steps.
Use --steps N to change run length. The strategy-specific launchers accept the same option.
For diagnostics, use --profile-step N with optional --profile-ranks 0,8.

Use hosts.2node.example for the two Pod IPs and names, namespace, Deployment,
and the absolute paths for shared data, model weights, frameworks and dependencies.
Run --dry-run to show the effective settings without contacting the cluster.
EOF
}

die() { printf 'InsQABench: %s\n' "$*" >&2; exit 1; }

dry_run=0 steps= global= transport= profile= grads= profile_step=0 selected_trace_ranks=
while (( $# )); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry_run=1; shift ;;
        --steps|--global-batch|--expert-transport|--profile|--main-grads-dtype|--profile-step|--profile-ranks)
            (( $# >= 2 )) || die "Missing value for $1."
            [[ -n $2 ]] || die "Empty value for $1."
            case $1 in
                --steps) steps=$2 ;;
                --global-batch) global=$2 ;;
                --expert-transport) transport=$2 ;;
                --profile) profile=$2 ;;
                --main-grads-dtype) grads=$2 ;;
                --profile-step) profile_step=$2 ;;
                --profile-ranks) selected_trace_ranks=$2 ;;
            esac
            shift 2 ;;
        --*) die "Unknown option: $1." ;;
        *) break ;;
    esac
done
[[ $# == 1 ]] || { usage >&2; exit 2; }
hostfile=$1
[[ -f $hostfile && -r $hostfile ]] || die "Cannot read hostfile: $hostfile"

hosts=() pods=()
declare -A seen_hosts=() seen_pods=() seen_settings=()
host_pattern='^[[:space:]]*([0-9]{1,3}(\.[0-9]{1,3}){3})[[:space:]]+slots=8[[:space:]]+#[[:space:]]+pod=([a-z0-9]([-a-z0-9]*[a-z0-9])?)[[:space:]]*$'
env_pattern='^[[:space:]]*#[[:space:]]+env[[:space:]]+([A-Z][A-Z0-9_]*)=([-a-zA-Z0-9_./:+,]+)[[:space:]]*$'
env_prefix='^[[:space:]]*#[[:space:]]+env([[:space:]]|$)'
line_no=0
while IFS= read -r line || [[ -n $line ]]; do
    (( line_no += 1 ))
    line=${line%$'\r'}
    if [[ $line =~ $env_prefix ]]; then
        [[ $line =~ $env_pattern ]] || die "$hostfile:$line_no: expected '# env KEY=value' with a literal value."
        key=${BASH_REMATCH[1]} value=${BASH_REMATCH[2]}
        case $key in
            QWEN36_ROOT|QWEN36_MODEL_DIR|QWEN36_MEGATRON_STACK|QWEN36_SWIFT_DEPS|QWEN36_K8S_NAMESPACE|\
            QWEN36_K8S_DEPLOYMENT|QWEN36_IMAGE_DIGEST|INSQABENCH_TRAIN_FILE|MCCL_SOCKET_IFNAME|MASTER_PORT|\
            BENCHMARK_TIMEOUT_SECONDS|PYTORCH_JIT|QWEN36_SFT_PROFILE|QWEN36_EXPERT_TRANSPORT|QWEN36_ACE_TOKEN_CAPACITY|QWEN36_MAIN_GRADS_DTYPE|\
            QWEN36_GLOBAL_BATCH|QWEN36_TRAIN_STEPS|QWEN36_SAVE_ACTIVATION_LAYERS|QWEN36_MATE_WGRAD|\
            QWEN36_STAGE_RECOMPUTE_LAYERS|QWEN36_FLA_PACKED_KKT|QWEN36_CAPTURE_PACKED_GDN|QWEN36_TILED_VOCAB_CE|QWEN36_HEAD_RECOMPUTE_ROWS|QWEN36_SINGLE_PARAM_GATHER) ;;
            *) die "$hostfile:$line_no: unknown runtime setting $key." ;;
        esac
        [[ ! ${seen_settings[$key]+x} ]] || die "$hostfile:$line_no: duplicate runtime setting $key."
        seen_settings[$key]=1
        if [[ ! -v $key ]]; then printf -v "$key" '%s' "$value"; fi
        continue
    fi
    [[ $line =~ ^[[:space:]]*(#.*)?$ ]] && continue
    [[ $line =~ $host_pattern ]] || die "$hostfile:$line_no: expected 'IPv4 slots=8 # pod=NAME'."
    host=${BASH_REMATCH[1]} pod=${BASH_REMATCH[3]}
    IFS=. read -r -a octets <<< "$host"
    for octet in "${octets[@]}"; do
        [[ $octet == 0 || $octet != 0* ]] && (( octet <= 255 )) || die "$hostfile:$line_no: invalid IPv4 address $host."
    done
    [[ ! ${seen_hosts[$host]+x} && ! ${seen_pods[$pod]+x} ]] || die "$hostfile:$line_no: duplicate host or Pod."
    seen_hosts[$host]=1 seen_pods[$pod]=1
    hosts+=("$host") pods+=("$pod")
done < "$hostfile"
(( ${#hosts[@]} == 2 )) || die "$hostfile: expected exactly two 8-GPU hosts."

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
common="$script_dir/../datacomp/scripts"
sft_common="$script_dir/../synthetic_sft/entry/common"
# Explicit topology selections keep the historical defaults for experiment hostfiles.
profile=${profile:-${QWEN36_SFT_PROFILE:-}}
if [[ -z $profile && ${QWEN36_CAPTURE_PACKED_GDN:-0} == 1 ]]; then
    profile=pp4ep4
fi
if [[ -z $profile ]]; then
    profile=pp1ep8
    # The recommended recipe is shared by the short and long launchers.
    : "${QWEN36_GLOBAL_BATCH:=128}" "${QWEN36_EXPERT_TRANSPORT:=ace}" "${QWEN36_ACE_TOKEN_CAPACITY:=16384}"
    : "${QWEN36_MAIN_GRADS_DTYPE:=bf16}" "${QWEN36_FLA_PACKED_KKT:=1}" "${QWEN36_TILED_VOCAB_CE:=1}"
    : "${QWEN36_SINGLE_PARAM_GATHER:=1}" "${PYTORCH_JIT:=0}"
    if [[ ${grads:-$QWEN36_MAIN_GRADS_DTYPE} == bf16 ]]; then
        : "${QWEN36_MATE_WGRAD:=direct}"
    fi
    if [[ $QWEN36_TILED_VOCAB_CE == 1 ]]; then
        : "${QWEN36_HEAD_RECOMPUTE_ROWS:=4096}"
    fi
    # The long launcher saves selected activations instead of using block-based recomputation.
    if [[ -z ${QWEN36_SAVE_ACTIVATION_LAYERS:-} ]]; then
        : "${QWEN36_STAGE_RECOMPUTE_LAYERS:=39}"
    fi
fi
# Site settings are read from the hostfile. The dataset defaults to the pinned split
# under the shared root, and the image digest is pinned to the delivery image.
root=${QWEN36_ROOT:-/workspace/qwen36}
root=${root%/}
model=${QWEN36_MODEL_DIR:-"$root/models/Qwen3.6-35B-A3B"}
dataset=${INSQABENCH_TRAIN_FILE:-"$root/data/InsQABench.5feac38b/commonsense_train.json"}
stack=${QWEN36_MEGATRON_STACK:-/home/deepseekv4}
deps=${QWEN36_SWIFT_DEPS:-"$root/deps/qwen-vl-utils:$root/deps/fla"}
namespace=${QWEN36_K8S_NAMESPACE:-default}
deployment=${QWEN36_K8S_DEPLOYMENT:-qwen36-train}
digest=${QWEN36_IMAGE_DIGEST:-sha256:b91601ac87255e93bd97f2f7593c91fa65fcf8a7cd360cbe70028a2cb3694a45}
iface=${MCCL_SOCKET_IFNAME:-bond0}
port=${MASTER_PORT:-29659}
stage_recompute=${QWEN36_STAGE_RECOMPUTE_LAYERS:-}
retain_layers=${QWEN36_SAVE_ACTIVATION_LAYERS:-}
retain_gdn=${QWEN36_SAVE_GDN_LAYERS:-}
packed_kkt=${QWEN36_FLA_PACKED_KKT:-0}
grouped_gdn=${QWEN36_FLA_GROUPED_GDN:-1}
capture_gdn=${QWEN36_CAPTURE_PACKED_GDN:-0}
tiled_vocab_ce=${QWEN36_TILED_VOCAB_CE:-0}
head_recompute_rows=${QWEN36_HEAD_RECOMPUTE_ROWS:-0}
retain_ce_stats=${QWEN36_HEAD_RETAIN_CE_STATS:-0}
packed_attention=${QWEN36_PACKED_ATTENTION_BACKEND:-sdpa}
case $packed_attention in
    sdpa|fa2-expanded|fa2-native|fa3-expanded|fa3-native) ;;
    *) die "Unknown packed attention backend: $packed_attention." ;;
esac
single_param_gather=${QWEN36_SINGLE_PARAM_GATHER:-0}
mate_wgrad=${QWEN36_MATE_WGRAD:-0}
fla_rmsnorm=${QWEN36_FLA_RMSNORM:-0}
[[ $fla_rmsnorm =~ ^[01]$ ]] || die "FLA RMSNorm accepts 0 or 1."
te_rmsnorm=${QWEN36_TE_RMSNORM:-0}
[[ $te_rmsnorm =~ ^[01]$ ]] || die "TE RMSNorm accepts 0 or 1."
(( ! (te_rmsnorm && fla_rmsnorm) )) || die "Select one fused RMSNorm backend."
steps=${steps:-${QWEN36_TRAIN_STEPS:-20}}
global=${global:-${QWEN36_GLOBAL_BATCH:-64}}
transport=${transport:-${QWEN36_EXPERT_TRANSPORT:-deepep}}
grads=${grads:-${QWEN36_MAIN_GRADS_DTYPE:-fp32}}
[[ $grads == fp32 || $grads == bf16 ]] || die "--main-grads-dtype must be fp32 or bf16."
case $profile in
    pp4ep4|pp4ep4-tail8) dp=4; trace_ranks=0,4,8,12 ;;
    pp2ep8) dp=8; trace_ranks=0,8 ;;
    pp1ep8) dp=16; trace_ranks=0 ;;
    *) die "--profile must be pp4ep4, pp4ep4-tail8, pp2ep8 or pp1ep8." ;;
esac
for path in "$root" "$model" "$dataset" "$stack"; do
    [[ $path =~ ^/[-a-zA-Z0-9_./+]+$ ]] || die "Expected an absolute shared or container path: $path"
done
[[ $deps =~ ^/[-a-zA-Z0-9_./+]+(:/[-a-zA-Z0-9_./+]+)*$ ]] ||
    die "QWEN36_SWIFT_DEPS must be a colon-separated list of absolute paths."
for name in "$namespace" "$deployment"; do
    [[ $name =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ ]] || die "Invalid namespace or Deployment name: $name"
done
[[ $digest =~ ^sha256:[a-f0-9]{64}$ ]] || die "Invalid image digest."
[[ $steps =~ ^[1-9][0-9]{0,7}$ ]] || die "--steps must be a positive integer."
[[ $global =~ ^[1-9][0-9]{0,7}$ ]] && (( global % dp == 0 )) ||
    die "--global-batch must be a positive multiple of $dp for $profile."
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) ||
    die "MASTER_PORT must be between 1 and 65535."
# Allow 72 seconds per step for longer runs, with a one-hour minimum.
timeout=${BENCHMARK_TIMEOUT_SECONDS:-$(( steps > 50 ? steps * 72 : 3600 ))}
[[ $timeout =~ ^[1-9][0-9]{0,9}$ ]] && (( timeout >= 60 )) ||
    die "BENCHMARK_TIMEOUT_SECONDS must be at least 60."
[[ $profile_step =~ ^(0|[1-9][0-9]{0,7})$ ]] && (( profile_step <= steps )) ||
    die "The profile step must be between zero and the total number of steps."
if [[ -n $selected_trace_ranks ]]; then
    (( profile_step > 0 )) || die "--profile-ranks requires a positive --profile-step."
    [[ $selected_trace_ranks =~ ^([0-9]|1[0-5])(,([0-9]|1[0-5]))*$ ]] ||
        die "--profile-ranks must be a comma-separated list of ranks from 0 to 15."
    declare -A seen_trace_ranks=()
    IFS=, read -r -a requested_ranks <<< "$selected_trace_ranks"
    for rank in "${requested_ranks[@]}"; do
        [[ ! ${seen_trace_ranks[$rank]+x} ]] || die "Duplicate profile rank: $rank."
        seen_trace_ranks[$rank]=1
    done
    trace_ranks=$selected_trace_ranks
fi
if [[ -n $stage_recompute ]]; then
    [[ $stage_recompute =~ ^(0|[1-9][0-9]?)(,(0|[1-9][0-9]?))*$ ]] ||
        die "QWEN36_STAGE_RECOMPUTE_LAYERS needs one non-negative count per stage."
    case $profile in
        pp4ep4) max_layers=(10 10 10 10) ;;
        pp4ep4-tail8) max_layers=(10 11 11 8) ;;
        pp2ep8) max_layers=(19 21) ;;
        pp1ep8) max_layers=(40) ;;
    esac
    IFS=, read -r -a replay_layers <<< "$stage_recompute"
    (( ${#replay_layers[@]} == ${#max_layers[@]} )) ||
        die "Specify one recompute count per stage."
    for stage in "${!max_layers[@]}"; do
        (( replay_layers[stage] <= max_layers[stage] )) ||
            die "Recompute count exceeds the decoder layer count for stage $stage."
    done
fi
[[ $packed_kkt =~ ^[01]$ && $capture_gdn =~ ^[01]$ ]] ||
    die "QWEN36_FLA_PACKED_KKT and QWEN36_CAPTURE_PACKED_GDN each accept 0 or 1."
if [[ -n $retain_layers ]]; then
    [[ $retain_layers =~ ^[1-9][0-9]?(,[1-9][0-9]?)*$ ]] ||
        die "QWEN36_SAVE_ACTIVATION_LAYERS needs comma-separated decoder layer numbers."
    [[ $profile == pp1ep8 && -z $stage_recompute ]] ||
        die "Selected activation retention needs PP1/EP8 and full-uniform recompute."
fi
if [[ -n $retain_gdn ]]; then
    [[ $retain_gdn =~ ^[1-9][0-9]?(,[1-9][0-9]?)*$ && -n $retain_layers ]] ||
        die "GDN retention needs an explicit layer list and a full-uniform checkpoint recipe."
fi
[[ $tiled_vocab_ce =~ ^[01]$ ]] || die "QWEN36_TILED_VOCAB_CE accepts 0 or 1."
[[ $head_recompute_rows =~ ^(0|[1-9][0-9]{0,4})$ ]] && (( head_recompute_rows < 16384 )) ||
    die "QWEN36_HEAD_RECOMPUTE_ROWS needs a count below 16384."
(( head_recompute_rows == 0 || tiled_vocab_ce == 1 )) || die "Head recompute requires tiled cross-entropy."
[[ $retain_ce_stats =~ ^[01]$ ]] || die "CE stats retention accepts 0 or 1."
(( retain_ce_stats == 0 || head_recompute_rows > 0 )) || die "CE stats retention requires head recompute."
[[ $single_param_gather =~ ^[01]$ ]] || die "QWEN36_SINGLE_PARAM_GATHER accepts 0 or 1."
[[ $mate_wgrad == 0 || (($mate_wgrad == direct || $mate_wgrad == full) && $profile == pp1ep8 && $grads == bf16) ]] ||
    die "MATE direct wgrad requires PP1/EP8 and BF16 main gradients."
if [[ -v PYTORCH_JIT && ! $PYTORCH_JIT =~ ^[01]$ ]]; then
    die "PYTORCH_JIT accepts 0 or 1."
fi
if (( capture_gdn && (steps != 1 || packed_kkt || profile_step) )) || [[ $capture_gdn == 1 && -n $stage_recompute ]]; then
    die "Packed GDN capture requires --steps 1 and the default recompute and KKT paths, with profiling off."
fi
trace=0
if (( profile_step )); then trace=1; fi
expert_load_step=${QWEN36_ROUTE_AUDIT_STEP:-0}
[[ $expert_load_step =~ ^(0|[1-9][0-9]{0,5})$ ]] && (( expert_load_step <= steps )) ||
    die "The routed expert-load audit step must be within the run."
case $transport in
    alltoall|deepep) use_ace=0; capacity=0 ;;
    ace)
        use_ace=1
        capacity=${QWEN36_ACE_TOKEN_CAPACITY:-32768}
        [[ $capacity =~ ^[1-9][0-9]{0,7}$ ]] && (( capacity >= 16384 )) ||
            die "ACE capacity must cover one 16K pack."
        ;;
    *) die "Expected alltoall, deepep or ace expert transport." ;;
esac

adam_moments=${QWEN36_ADAM_MOMENTS:-fp32}
[[ $adam_moments == fp32 || $adam_moments == bf16 ]] || die "Expected fp32 or bf16 Adam moments."
mate_gdn_prefill=${QWEN36_MATE_GDN_PREFILL:-0}
[[ $mate_gdn_prefill =~ ^[01]$ ]] || die "The MATE GDN prefill switch expects 0 or 1."
if (( mate_gdn_prefill )); then
    [[ $profile == pp1ep8 && $packed_kkt == 1 && $grouped_gdn == swift_packed ]] ||
        die "MATE GDN prefill requires the Swift packed Q/K recipe."
fi
mate_gdn_state=${QWEN36_MATE_GDN_SAVE_STATE:-0}
[[ $mate_gdn_state =~ ^[01]$ ]] && (( ! mate_gdn_state || mate_gdn_prefill )) ||
    die "MATE training-state reuse requires MATE GDN prefill."
tune_gdn_backward=${QWEN36_FLA_GDN_BWD_TUNE:-0}
[[ $tune_gdn_backward =~ ^[01]$ ]] || die "The FLA GDN backward switch expects 0 or 1."
if (( tune_gdn_backward )); then
    [[ $grouped_gdn == swift_packed ]] || die "Tuned GDN backward requires the Swift packed Q/K recipe."
fi
balance_experts=${QWEN36_INSQA_BALANCE_EXPERTS:-0}
[[ $balance_experts =~ ^[01]$ ]] || die "The balanced expert switch expects 0 or 1."
expert_layout=${QWEN36_INSQA_EXPERT_LAYOUT:-balanced}
case $expert_layout in
    balanced) expert_plan=insqa-ep8-expert-placement.json ;;
    colocated) expert_plan=insqa-ep8-colocation.json ;;
    exact-peer) expert_plan=insqa-ep8-exact-peer.json ;;
    paired-peer) expert_plan=insqa-ep8-paired-peer.json ;;
    *) die "Expected balanced, colocated, exact-peer or paired-peer expert layout." ;;
esac
if (( balance_experts )); then
    [[ $profile == pp1ep8 && $use_ace == 1 ]] || die "Balanced experts require PP1/EP8 ACE."
fi
route_sample_step=${QWEN36_ROUTE_SAMPLE_STEP:-0}
[[ $route_sample_step =~ ^(0|[1-9][0-9]{0,5})$ ]] && (( route_sample_step <= steps )) ||
    die "The route sample step must be within the run."
if (( route_sample_step && ! balance_experts )); then die "Route sampling requires the balanced expert recipe."; fi
ep_overlap=${QWEN36_PACKED_EP_SCHEDULE:-0}
[[ $ep_overlap =~ ^[01]$ ]] || die "The experimental EP overlap switch expects 0 or 1."
[[ $mate_wgrad != full || $ep_overlap == 0 ]] ||
    die "MATE expert forward and input-gradient kernels require the serial ACE schedule."
(( ! mate_gdn_state || ! ep_overlap )) ||
    die "MATE training-state reuse currently requires serial activation checkpoint replay."
shared_overlap=${QWEN36_SHARED_EXPERT_OVERLAP:-0}
[[ $shared_overlap =~ ^[01]$ ]] || die "The shared-expert overlap switch expects 0 or 1."
replay_combine=${QWEN36_SKIP_REPLAY_COMBINE:-0}
[[ $replay_combine =~ ^[01]$ ]] || die "The replay combine switch expects 0 or 1."
replay_tail=${QWEN36_SKIP_REPLAY_MOE_TAIL:-0}
[[ $replay_tail =~ ^[01]$ ]] && (( ! replay_tail || replay_combine )) ||
    die "Skipping the replay expert tail requires skipping replay combine."
replay_dispatch=${QWEN36_ACE_REPLAY:-0}
[[ $replay_dispatch =~ ^[01]$ ]] && (( ! replay_dispatch || replay_tail )) ||
    die "Reusing the ACE dispatch layout requires the serial replay-tail recipe."
replay_diagnostic=${QWEN36_ACE_REPLAY_DIAGNOSTIC:-0}
[[ $replay_diagnostic =~ ^[01]$ ]] && (( ! replay_diagnostic || replay_dispatch )) ||
    die "The ACE layout diagnostic requires the dispatch replay launcher."
replay_stable_layers=${QWEN36_ACE_REPLAY_STABLE_LAYERS:-0}
[[ $replay_stable_layers =~ ^[01]$ ]] && (( ! replay_stable_layers || (replay_dispatch && ! replay_diagnostic) )) ||
    die "Selective layout replay requires the dispatch replay launcher with diagnostics off."
payload_sample=${QWEN36_ACE_PAYLOAD_SAMPLE:-0}
[[ $payload_sample =~ ^[01]$ ]] || die "ACE payload sampling expects 0 or 1."
replay_payload=${QWEN36_ACE_REPLAY_PAYLOAD:-0}
conv_adjoint=${QWEN36_FLA_CONV_ADJOINT:-0}
local_numa=${QWEN36_LOCAL_NUMA:-0}
cache_expert_counts=${QWEN36_MATE_CACHE_EXPERT_COUNTS:-0}
[[ $cache_expert_counts =~ ^[01]$ ]] && (( ! cache_expert_counts || ! ep_overlap )) ||
    die "Caching expert token counts requires the serial MATE schedule."
[[ $local_numa =~ ^[01]$ ]] || die "GPU-local CPU affinity expects 0 or 1."
[[ $conv_adjoint =~ ^[01]$ ]] || die "Packed convolution adjoint expects 0 or 1."
(( ! payload_sample || replay_payload )) || die "ACE payload sampling requires payload replay."
[[ $replay_payload =~ ^[01]$ ]] && (( ! replay_payload || (replay_dispatch && ! replay_diagnostic && ! replay_stable_layers) )) ||
    die "ACE payload reuse requires the full serial layout replay entry."
if (( replay_combine )); then
    [[ $mate_wgrad == full && $use_ace == 1 && $ep_overlap == 0 ]] ||
        die "Replay combine requires the serial MATE full ACE recipe."
fi
if (( shared_overlap )); then
    [[ $profile == pp1ep8 && $transport == ace && $ep_overlap == 0 ]] ||
        die "Shared-expert overlap requires the serial PP1/EP8 ACE schedule."
fi
fence_ace_combine=${QWEN36_PACKED_EP_COMBINE_EVENT:-0}
[[ $fence_ace_combine =~ ^[01]$ ]] && (( ! fence_ace_combine || ep_overlap )) ||
    die "ACE combine event diagnostics require the packed EP schedule."
protect_ace_reuse=${QWEN36_PACKED_EP_REUSE_FENCE:-0}
[[ $protect_ace_reuse =~ ^[01]$ ]] && (( ! protect_ace_reuse || fence_ace_combine )) ||
    die "ACE staging reuse diagnostics require the combine event diagnostic."
single_ace_slot=${QWEN36_PACKED_EP_SINGLE_BUFFER:-0}
[[ $single_ace_slot =~ ^[01]$ ]] && (( ! single_ace_slot || protect_ace_reuse )) ||
    die "The single ACE buffer experiment requires the reuse fence."
ace_buffers=1
if (( ep_overlap )); then
    [[ $profile == pp1ep8 && $use_ace == 1 && $grads == bf16 && $stage_recompute == 39 && -z $retain_layers ]] ||
        die "Packed EP overlap requires the default PP1/EP8 BF16 ACE recipe."
    ace_buffers=$((2 - single_ace_slot))
fi

# Keep the bundle list here so a dry run can catch an incomplete checkout.
config="$script_dir/configs/insqa-megatron-sft.argv"
worker_sources=(
    "$common/benchmark_fla.py"
    "$common/benchmark_megatron_sft.py"
    "$common/datacomp_bridge_flops.py"
    "$common/megatron_ace_capacity.py"
    "$common/megatron_loss_reporting.py"
    "$common/megatron_musa_sdpa.py"
    "$common/megatron_musa_stream_autotune.py"
    "$script_dir/scripts/megatron_te_permutation_prefix.py"
    "$common/megatron_weighted_swiglu.py"
    "$common/profile_megatron_step.py"
    "$common/run_pod_megatron_benchmark.sh"
    "$common/summarize_megatron_sft.py"
    "$sft_common/megatron_sparse_sft_head.py"
    "$script_dir/scripts/prepare_insqa_megatron.py"
    "$script_dir/scripts/summarize_insqa.py"
)
if [[ $mate_wgrad == direct || $mate_wgrad == full ]]; then worker_sources+=("$common/megatron_mate_wgrad.py"); fi
if (( te_rmsnorm )); then worker_sources+=("$common/megatron_te_rmsnorm.py"); fi
if (( fla_rmsnorm )); then worker_sources+=("$common/megatron_fla_rmsnorm.py"); fi
if (( mate_gdn_prefill )); then worker_sources+=("$script_dir/scripts/megatron_fla_mate_prefill.py"); fi
if (( mate_gdn_state )); then
    worker_sources+=("$script_dir/scripts/megatron_fla_mate_state.py" "$script_dir/scripts/mate_train_state_source.py")
fi
if (( tune_gdn_backward )); then worker_sources+=("$script_dir/scripts/megatron_fla_gdn_backward.py"); fi
if (( conv_adjoint )); then worker_sources+=("$script_dir/scripts/megatron_fla_conv_adjoint.py"); fi
if (( local_numa )); then worker_sources+=("$script_dir/scripts/megatron_rank_numa.py"); fi
if (( balance_experts )); then
    worker_sources+=("$script_dir/scripts/megatron_expert_placement.py"
                     "$script_dir/configs/$expert_plan")
fi
if (( ep_overlap )); then worker_sources+=("$script_dir/scripts/megatron_packed_ep_schedule.py"); fi
if (( replay_combine )); then worker_sources+=("$script_dir/scripts/megatron_replay_combine.py"); fi
if (( replay_dispatch )); then worker_sources+=("$script_dir/scripts/megatron_ace_replay.py"); fi
if (( payload_sample )); then worker_sources+=("$script_dir/scripts/probe_bf16_exponent_range.py"); fi
if (( single_param_gather )); then worker_sources+=("$common/megatron_param_sync.py"); fi
if [[ -n $retain_layers ]]; then worker_sources+=("$common/megatron_retain_decoder_activations.py"); fi
if (( capture_gdn )); then worker_sources+=("$script_dir/scripts/probe_packed_kkt.py"); fi
if (( tiled_vocab_ce )); then worker_sources+=("$sft_common/megatron_tiled_vocab_cross_entropy.py"); fi
for file in "$config" "${worker_sources[@]}"; do
    [[ -f $file && -r $file ]] || die "Missing source file: $file. Restore the full example or extract the source backup."
done

printf 'mode=sft profile=%s world_size=16 seq_length=16384 micro_batch=1 global_batch=%s steps=%s expert_transport=%s ace_capacity=%s profile_step=%s master=%s:%s\n' \
    "$profile" "$global" "$steps" "$transport" "$capacity" "$profile_step" "${hosts[0]}" "$port"
printf 'deployment=%s/%s\nimage_digest=%s\nshared_root=%s\nmodel=%s\ndataset=%s\n' \
    "$namespace" "$deployment" "$digest" "$root" "$model" "$dataset"
printf 'stage_recompute=%s packed_kkt=%s capture_packed_gdn=%s\n' "${stage_recompute:-uniform}" "$packed_kkt" "$capture_gdn"
printf 'main_grads_dtype=%s tiled_vocab_ce=%s\n' "$grads" "$tiled_vocab_ce"
printf 'head_recompute_rows=%s single_param_gather=%s\n' "$head_recompute_rows" "$single_param_gather"
printf 'packed_attention_backend=%s head_retain_ce_stats=%s\n' "$packed_attention" "$retain_ce_stats"
if [[ -n $retain_layers ]]; then printf 'retained_decoder_layers=%s\n' "$retain_layers"; fi
if [[ -n $retain_gdn ]]; then printf 'retained_gdn_layers=%s\n' "$retain_gdn"; fi
if [[ -v PYTORCH_JIT ]]; then printf 'pytorch_jit=%s\n' "$PYTORCH_JIT"; fi
for rank in "${!pods[@]}"; do
    printf 'node_rank=%s host=%s pod=%s/%s\n' "$rank" "${hosts[$rank]}" "$namespace" "${pods[$rank]}"
done
if [[ $adam_moments == bf16 ]]; then printf 'adam_moments=bf16\n'; fi
if [[ $grouped_gdn == swift_packed ]]; then printf 'swift_packed_qk=1\n'; fi
if (( mate_gdn_prefill )); then printf 'mate_gdn_prefill=1\n'; fi
if (( mate_gdn_state )); then printf 'mate_gdn_state_reuse=1\n'; fi
if (( tune_gdn_backward )); then printf 'tuned_fla_gdn_backward=1\n'; fi
if (( conv_adjoint )); then printf 'packed_conv_adjoint=1\n'; fi
if (( local_numa )); then printf 'gpu_local_cpu_affinity=1\n'; fi
if (( cache_expert_counts )); then printf 'mate_cache_expert_counts=1\n'; fi
if (( te_rmsnorm )); then printf 'te_zero_centered_rmsnorm=1\n'; fi
if (( fla_rmsnorm )); then printf 'fla_zero_centered_rmsnorm=1\n'; fi
if (( balance_experts )); then printf 'balanced_experts=1\n'; fi
if (( balance_experts )); then printf 'expert_layout=%s\n' "$expert_layout"; fi
if (( route_sample_step )); then printf 'expert_route_sample_step=%s\n' "$route_sample_step"; fi
if (( expert_load_step )); then printf 'expert_load_step=%s\n' "$expert_load_step"; fi
if (( ep_overlap )); then printf 'packed_ep_schedule=1 ace_buffers=%s\n' "$ace_buffers"; fi
if (( shared_overlap )); then printf 'shared_expert_overlap=1\n'; fi
if (( replay_combine )); then printf 'skip_replay_combine=1\n'; fi
if (( replay_tail )); then printf 'skip_replay_moe_tail=1\n'; fi
if (( replay_dispatch )); then printf 'replay_ace_dispatch_layout=1\n'; fi
if (( replay_diagnostic )); then printf 'replay_ace_route_diagnostic=1\n'; fi
if (( replay_stable_layers )); then printf 'replay_ace_stable_layers=1\n'; fi
if (( replay_payload )); then printf 'replay_ace_bf16_payload=1\n'; fi
if [[ $mate_wgrad == full ]]; then printf 'mate_expert_full_projection=1\n'; fi
if (( fence_ace_combine )); then printf 'ace_combine_payload_event=1\n'; fi
if (( protect_ace_reuse )); then printf 'ace_combine_slot_reuse_fence=1\n'; fi
if (( profile_step )); then printf 'profile_ranks=%s\n' "$trace_ranks"; fi
if (( dry_run )); then exit 0; fi

command -v kubectl >/dev/null || die "kubectl is required on the control host."
kube=(kubectl -n "$namespace")
uid=$("${kube[@]}" get deployment "$deployment" --request-timeout=10s -o 'jsonpath={.metadata.uid}') ||
    die "Cannot read Deployment $namespace/$deployment. Check kubectl context and hostfile settings."
identity_path='{.status.phase}|{.status.conditions[?(@.type=="Ready")].status}|{.spec.hostNetwork}|{.status.podIP}|{.status.hostIP}|{.status.containerStatuses[?(@.name=="main")].imageID}|{.metadata.deletionTimestamp}'
for rank in "${!pods[@]}"; do
    pod=${pods[$rank]} host=${hosts[$rank]}
    identity=$("${kube[@]}" get pod "$pod" --request-timeout=10s -o "jsonpath=$identity_path") ||
        die "Cannot read Pod $namespace/$pod. Refresh the hostfile from kubectl get pods -o wide."
    [[ $identity == "Running|True|true|$host|$host|"*"$digest|" ]] || die "Pod readiness, host identity or image changed: $pod."
    owner=$("${kube[@]}" get pod "$pod" --request-timeout=10s -o 'jsonpath={.metadata.ownerReferences[?(@.controller==true)].name}')
    [[ -n $uid && -n $owner ]] || die "Missing workload owner for $pod."
    actual_uid=$("${kube[@]}" get rs "$owner" --request-timeout=10s -o 'jsonpath={.metadata.ownerReferences[?(@.controller==true)].uid}')
    [[ $actual_uid == "$uid" ]] || die "Pod $pod does not belong to deployment $deployment."
    "${kube[@]}" exec "$pod" -c main -- bash -ec '
        die() { printf "%s\n" "$*" >&2; exit 1; }
        test "$(cat "$1/download/verify.exit")" = 0 || die "Missing verified model marker under $1/download."
        test -r "$2/config.json" && test -r "$2/model.safetensors.index.json" || die "Model files not found: $2"
        test -r "$3" || die "InsQABench training file not found: $3"
        test -w "$1/runs" || die "Create a writable shared run directory: $1/runs"
        IFS=: read -r -a paths <<< "$4"
        for path in "${paths[@]}"; do test -d "$path" || die "Missing Python dependency directory: $path"; done
        for repo in ms-swift Megatron-LM mcore-bridge megatron-lm-musa-patch; do
            git -C "$9/$repo" rev-parse --verify HEAD >/dev/null || die "Missing framework checkout: $9/$repo"
        done
        if [[ ${10} == swift_packed ]]; then
            grep -Fq swift_packed "$9/ms-swift/swift/model/models/qwen.py" ||
                die "Use a QWEN36_MEGATRON_STACK with the Swift packed Q/K patch for this launcher."
        fi
        ip -4 -o addr show dev "$5" | grep -Fq -- " $6/" || die "Host IP $6 not found on network interface $5."
        gmi=$(mthreads-gmi)
        test "$(grep -Ec "^[[:space:]]*[0-9]+[[:space:]]+[^[:space:]]+.*\|[0-9A-Fa-f:]+\.0[[:space:]]*\|" <<< "$gmi")" = 8 ||
            die "Expected eight visible MUSA cards."
        grep -Fq "No running processes found" <<< "$gmi" || die "The Pod already has a GPU process."
        flock -n /tmp/gl-qwen36-benchmark.lock true || die "Another benchmark is starting or running in this Pod."
        if [[ $7 == 0 ]]; then
            listeners=$(ss -H -ltn "( sport = :$8 )")
            test -z "$listeners" || die "Rendezvous port $8 is in use. Set MASTER_PORT in the hostfile."
        fi
    ' bash "$root" "$model" "$dataset" "$deps" "$iface" "$host" "$rank" "$port" "$stack" "$grouped_gdn" ||
        die "Preflight failed in $namespace/$pod. See the check above."
done

client_logs=$(mktemp -d "${TMPDIR:-/tmp}/insqabench-megatron-client.XXXXXXXX")
bundle="$client_logs/bundle"
mkdir -p "$bundle/scripts" "$bundle/configs"
# Send the same source to both Pods through their shared run directory.
cp "${worker_sources[@]}" "$bundle/scripts/"
cp "$config" "$bundle/configs/"
archive="$client_logs/entry.tar.gz"
tar -C "$bundle" -czf "$archive" scripts configs
checksum=$(sha256sum "$archive")
checksum=${checksum%% *}
run=$("${kube[@]}" exec -i "${pods[0]}" -c main -- bash -ec '
    staging=$(mktemp -d "$1/runs/qwen36-megatron.XXXXXXXX")
    cat > "$staging/entry.tar.gz"
    printf "%s  %s\n" "$2" "$staging/entry.tar.gz" | sha256sum -c >&2
    tar -xzf "$staging/entry.tar.gz" -C "$staging"
    python3 "$staging/scripts/prepare_insqa_megatron.py" --source "$3" --model "$4" \
        --base-argv "$staging/configs/insqa-megatron-sft.argv" --run-dir "$staging/train" \
        --profile "${10}" --main-grads-dtype "${11}" --steps "$5" --micro-batch 1 --global-batch "$6" \
        --length 16384 --packing 1 --expert-transport "$7" --stage-recompute "$8" --packed-kkt "$9" \
        --tiled-vocab-ce "${12}" --head-recompute-rows "${13}" --save-activation-layers "${14}" --ep-overlap "${15}" \
        --adam-moments "${16}" --shared-expert-overlap "${17}"
' bash "$root" "$checksum" "$dataset" "$model" "$steps" "$global" "$transport" "$stage_recompute" "$packed_kkt" "$profile" "$grads" "$tiled_vocab_ce" "$head_recompute_rows" "$retain_layers" "$ep_overlap" "$adam_moments" "$shared_overlap" < "$archive") ||
    die "Could not stage the source or prepare $dataset. See the error above."
[[ $run == "$root"/runs/qwen36-megatron.*/train && $run != *$'\n'* ]] || die "Unexpected run directory."
scripts="${run%/train}/scripts"
for pod in "${pods[@]}"; do
    "${kube[@]}" exec "$pod" -c main -- bash -ec '
        printf "%s  %s\n" "$1" "$2/../entry.tar.gz" | sha256sum -c
        sha256sum -c "$2/dataset.sha256"
    ' bash "$checksum" "$run"
done

printf 'run_dir=%s\nclient_logs=%s\n' "$run" "$client_logs"
worker_env=(
    MASTER_ADDR="${hosts[0]}" MASTER_PORT="$port" MCCL_SOCKET_IFNAME="$iface"
    BENCHMARK_TIMEOUT_SECONDS="$timeout" QWEN36_NUM_NODES=2 QWEN36_MEGATRON_STACK="$stack"
    QWEN36_SWIFT_DEPS="$deps" QWEN36_REQUIRE_FLA=1 QWEN36_TRAINING_MODE=sft
    TORCH_COMPILE_DISABLE=1 QWEN36_MUSA_STREAM_AUTOTUNE=1
    QWEN36_MUSA_SDPA=1 QWEN36_PACKED_ATTENTION_BACKEND="$packed_attention"
    QWEN36_DEFER_LOSS_REPORTING=1 QWEN36_WEIGHTED_SWIGLU=1
    QWEN36_FLA_GATED_RMSNORM=1 QWEN36_FLA_SHORT_CONV=1 QWEN36_FLA_GROUPED_GDN="$grouped_gdn"
    QWEN36_FLA_SEPARATE_KKT=1 QWEN36_TE_PERMUTATION_PREFIX=1
    QWEN36_STAGE_RECOMPUTE_LAYERS="$stage_recompute" QWEN36_FLA_PACKED_KKT="$packed_kkt"
    QWEN36_CAPTURE_PACKED_GDN="$capture_gdn"
    QWEN36_SPARSE_SFT_HEAD=1 QWEN36_FINGERPRINT_BATCH=1
    QWEN36_TILED_VOCAB_CE="$tiled_vocab_ce"
    QWEN36_HEAD_RETAIN_CE_STATS="$retain_ce_stats"
    QWEN36_HEAD_RECOMPUTE_ROWS="$head_recompute_rows" QWEN36_SINGLE_PARAM_GATHER="$single_param_gather"
    QWEN36_SAVE_ACTIVATION_LAYERS="$retain_layers" QWEN36_MATE_WGRAD="$mate_wgrad"
    QWEN36_SAVE_GDN_LAYERS="$retain_gdn" QWEN36_TE_RMSNORM="$te_rmsnorm" QWEN36_FLA_RMSNORM="$fla_rmsnorm"
    QWEN36_MATE_GDN_PREFILL="$mate_gdn_prefill" QWEN36_MATE_GDN_SAVE_STATE="$mate_gdn_state"
    QWEN36_FLA_GDN_BWD_TUNE="$tune_gdn_backward"
    QWEN36_ROUTE_AUDIT_STEP="$expert_load_step" QWEN36_AUDIT_EXPERT_LOAD="$((expert_load_step > 0))"
    USE_DEEPEP_ACE="$use_ace" QWEN36_ACE_TOKEN_CAPACITY="$capacity" DEEPEP_ACE_NUM_BUFFERS="$ace_buffers"
    QWEN36_PACKED_EP_SCHEDULE="$ep_overlap" QWEN36_ADAM_MOMENTS="$adam_moments"
    QWEN36_SHARED_EXPERT_OVERLAP="$shared_overlap" QWEN36_SKIP_REPLAY_COMBINE="$replay_combine"
    QWEN36_SKIP_REPLAY_MOE_TAIL="$replay_tail"
    QWEN36_ACE_REPLAY="$replay_dispatch"
    QWEN36_PACKED_EP_COMBINE_EVENT="$fence_ace_combine"
    QWEN36_PACKED_EP_REUSE_FENCE="$protect_ace_reuse"
    QWEN36_PROFILE_STEP="$profile_step" QWEN36_PROFILE_RANKS="$trace_ranks"
    QWEN36_PROFILE_PACKED_SFT="$trace" QWEN36_PROFILE_EXPERT_GEMM="$trace" QWEN36_PROFILE_PIPELINE_P2P="$trace"
    QWEN36_PROFILE_DEEPEP_ACE="$((trace * use_ace))"
)
if [[ -v PYTORCH_JIT ]]; then worker_env+=(PYTORCH_JIT="$PYTORCH_JIT"); fi
if (( conv_adjoint )); then worker_env+=(QWEN36_FLA_CONV_ADJOINT=1); fi
if (( local_numa )); then worker_env+=(QWEN36_LOCAL_NUMA=1); fi
if (( cache_expert_counts )); then worker_env+=(QWEN36_MATE_CACHE_EXPERT_COUNTS=1); fi
if (( replay_payload )); then
    worker_env+=(QWEN36_ACE_REPLAY_PAYLOAD=1 QWEN36_ACE_PAYLOAD_SAMPLE="$payload_sample" MEGATRON_ACTIVATION_REPLAY_CACHE_BYTES=6442450944)
elif (( replay_dispatch )); then
    worker_env+=(MEGATRON_ACTIVATION_REPLAY_CACHE_BYTES=2147483648)
fi
if (( replay_diagnostic )); then worker_env+=(QWEN36_ACE_REPLAY_DIAGNOSTIC=1); fi
if (( replay_stable_layers )); then worker_env+=(QWEN36_ACE_REPLAY_STABLE_LAYERS=1); fi
if (( balance_experts )); then
    worker_env+=(QWEN36_EXPERT_PLACEMENT="$scripts/$expert_plan" QWEN36_SAVE_CHECKPOINTS=0)
fi
if (( route_sample_step )); then
    worker_env+=(QWEN36_ROUTE_SAMPLE_STEP="$route_sample_step" QWEN36_ROUTE_SAMPLE_RANKS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)
fi
pids=()
for rank in "${!pods[@]}"; do
    "${kube[@]}" exec "${pods[$rank]}" -c main -- env "${worker_env[@]}" \
        bash "$scripts/run_pod_megatron_benchmark.sh" "$root" "$run" "$rank" "$scripts/benchmark_megatron_sft.py" \
        > "$client_logs/node$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in "${!pids[@]}"; do
    status=0
    wait "${pids[$rank]}" || status=$?
    printf 'node_rank=%s kubectl_exit=%s log=%s\n' "$rank" "$status" "$client_logs/node$rank.log"
    if (( status )); then failed=1; fi
done
(( failed == 0 )) || die "Training failed. See $client_logs and $run/train.node*.log."

"${kube[@]}" exec "${pods[0]}" -c main -- bash -ec '
    cd "$2"
    wait_for_file() {
        for attempt in {1..10}; do
            if [[ -s $1 ]]; then return; fi
            sleep 1
        done
        printf "Expected result file is missing: %s/%s\n" "$PWD" "$1" >&2
        return 1
    }
    for node in 0 1; do
        marker="launcher.node$node.exit"
        wait_for_file "$marker"
        [[ $(<"$marker") == 0 ]] || { printf "%s is nonzero\n" "$marker" >&2; exit 1; }
    done
    if (( $4 )); then
        wait_for_file packed-gdn.rank0.pt
        printf "packed_gdn=%s/packed-gdn.rank0.pt\n" "$PWD"
    elif (( $3 )); then
        IFS=, read -r -a ranks <<< "$5"
        for rank in "${ranks[@]}"; do wait_for_file "step$3.rank$rank.json.gz"; done
        printf "Trace directory=%s step=%s ranks=%s\n" "$PWD" "$3" "$5"
    else
        python3 "$1" "$PWD" > summary.json.tmp
        mv -T -- summary.json.tmp summary.json
        printf "summary=%s/summary.json\n" "$PWD"
        cat summary.json
    fi
' bash "$scripts/summarize_insqa.py" "$run" "$profile_step" "$capture_gdn" "$trace_ranks" ||
    die "Could not verify the results in $run. Worker logs remain in $client_logs."
