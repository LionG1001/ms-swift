#!/usr/bin/env bash
# Stage and launch one N-node pipeline-parallel Qwen SFT trial on this host (run on EVERY node).
#   TRIAL=... VARIANT=... NNODE=4 NODE_RANK=r MASTER_ADDR=<node0 ip> MB_PER_RANK=m RECOMP=... \
#   LAYOUT=... ROUTER_DTYPE=... EP=... PORT=... bash launch_pp.sh
# Node 0 stages the trial directory on the shared NFS; the other nodes wait for source.sha256.
#
# Layout: one pipeline stage per node (PP=NNODE), EP carved from the 8 DP ranks of a stage
# (EP=8 -> expert-DP 1, EP=4 -> expert-DP 2), allgather dispatcher, fused permute reuse,
# bf16 Adam moments, pipeline Send/Recv over plain TCP (qwen_tcp_p2p), 8192-token fixture.
#
# Variants:
#   RECOMP=none       no activation recompute (except swift's default core_attn selective)
#   RECOMP=selective  --recompute_granularity selective (core_attn only)
#   RECOMP=moe        selective + --recompute_modules core_attn moe (MoE block recomputed
#                     in backward for every micro-batch unless MOE_WINDOW limits it)
#   RECOMP=full       --recompute_granularity full (base script)
#   MOE_WINDOW=N      with RECOMP=moe: recompute MoE only for micro-batches k % (pp - rank) < N
#                     (Pipedream window rule); stages with one in-flight micro-batch never recompute
#   LAYOUT=even | uneven (PP4: 10/13/13/12) | uneven2 (PP2: 22/26)
#   ROUTER_DTYPE=bf16 -> --moe_router_dtype none (combine in bf16; numerics change)
#   SKIP_RANK1=1      skip the 1-rank expert optimizer group All-Gather/ReduceScatter self-copies
#   GLOO_P2P=1        install the inter-node transport patches (TCP p2p + chain collectives)
#   SFT_RDMA=0/1      RoCE env for MCCL (1 crashes at 8 ranks/node on this MCCL; kept for probes)
#   QWEN_GLOO_DEBUG=1 log every staged p2p / small collective
#   PROFILE=1, STEPS, PORT as before.
set -euo pipefail
root="${QWEN_ROOT:-/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201}"
image="${QWEN_IMAGE:-registry.mthreads.com/mcconline/training-suite:v2.2.2}"   # 四季青: harbor.mthreads.com:4433/his-test/training-suite:v2.2.2
# IN_CONTAINER=1 (the packaged image, see /opt/qwen-omni-mfu/launch.sh and run_node.sh): the patches are
# read from QWEN_SRC, the stage base from QWEN_BASE, and the staged container entry is exec'ed directly
# instead of `docker run` (no docker inside the container).
src="${QWEN_SRC:-$root/source}"
previous="${QWEN_BASE:-trials/base}"
: "${TRIAL:?}" "${VARIANT:?}" "${NODE_RANK:?}" "${MASTER_ADDR:?}" "${MB_PER_RANK:?}" "${RECOMP:?}"
NNODE="${NNODE:-2}"; PORT="${PORT:-29670}"; STEPS="${STEPS:-10}"; PROFILE="${PROFILE:-0}"
SKIP_RANK1="${SKIP_RANK1:-1}"; SFT_RDMA="${SFT_RDMA:-0}"; GLOO_P2P="${GLOO_P2P:-1}"
ROUTER_DTYPE="${ROUTER_DTYPE:-fp32}"; LAYOUT="${LAYOUT:-even}"; EP="${EP:-$NNODE}"; MOE_WINDOW="${MOE_WINDOW:-0}"
QWEN_GLOO_DEBUG="${QWEN_GLOO_DEBUG:-0}"; QWEN_MEMPROFILE="${QWEN_MEMPROFILE:-0}"; TCP_IFNAME="${TCP_IFNAME:-}"; ACE="${ACE:-0}"
[[ "$TRIAL" =~ ^[a-zA-Z0-9_-]+$ && "$NODE_RANK" =~ ^[0-9]+$ && "$NODE_RANK" -lt "$NNODE" ]]

if [[ "$NODE_RANK" == 0 ]]; then
    cd "$root"
    if [[ "${IN_CONTAINER:-0}" != 1 ]]; then
        if [[ -n "${QWEN_IMAGE_ID:-}" ]]; then test "$(docker image inspect --format '{{.Id}}' "$image")" = "$QWEN_IMAGE_ID"; fi   # optional pin
    fi
    dir=trials/$TRIAL
    test ! -e "$dir"
    mkdir "$dir" "$dir/project"
    cp -a "$previous/scripts" "$dir/project/"
    cp "$src"/start_sft_node.sh "$dir/"
    # The launcher's docker run passes a fixed -e allowlist: add the knobs this campaign needs,
    # allow node ranks 0..3 (stock accepts 0/1) and raise the container cap.
    sed -i 's/^    -e EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-fp32}" \\$/    -e EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-fp32}" \\\n    -e PP="${PP:-1}" -e MB_PER_RANK="${MB_PER_RANK:-1}" -e NNODES="${NNODES:-2}" \\\n    -e MCCL_DEBUG="${MCCL_DEBUG:-}" -e MCCL_DEBUG_SUBSYS="${MCCL_DEBUG_SUBSYS:-INIT,NET}" \\\n    -e QWEN_GLOO_DEBUG="${QWEN_GLOO_DEBUG:-0}" -e QWEN_SKIP_RANK1_SYNC="${QWEN_SKIP_RANK1_SYNC:-0}" \\\n    -e S5000_EP="${S5000_EP:-8}" -e QWEN_MEMPROFILE="${QWEN_MEMPROFILE:-0}" \\\n    -e QWEN_MOE_RECOMPUTE_WINDOW="${QWEN_MOE_RECOMPUTE_WINDOW:-0}" -e QWEN_MICROBATCHES_PER_STEP="${QWEN_MICROBATCHES_PER_STEP:-${MB_PER_RANK:-0}}" \\\n    -e QWEN_TCP_IFNAME="${QWEN_TCP_IFNAME:-}" -e QWEN_NO_COREATTN_RECOMP="${QWEN_NO_COREATTN_RECOMP:-0}" -e QWEN_NO_COREATTN_STAGE="${QWEN_NO_COREATTN_STAGE:-}" -e QWEN_CPU_PIN="${QWEN_CPU_PIN:-0}" -e QWEN_BUCKET_ALL_STAGES="${QWEN_BUCKET_ALL_STAGES:-0}" -e QWEN_TCP_ASYNC="${QWEN_TCP_ASYNC:-0}" -e QWEN_TORCH_COMPILE="${QWEN_TORCH_COMPILE:-0}" -e QWEN_COMPILE_STAGE="${QWEN_COMPILE_STAGE:-1}" -e QWEN_COMPILE_MODE="${QWEN_COMPILE_MODE:-default}" -e QWEN_COMPILE_REPORT="${QWEN_COMPILE_REPORT:-64}" -e QWEN_COMPILE_AUDIO="${QWEN_COMPILE_AUDIO:-0}" \\/' "$dir/start_sft_node.sh"
    sed -i 's/"\$node_rank" =~ ^\[01\]\$ /"$node_rank" =~ ^[0-3]\$ /' "$dir/start_sft_node.sh"
    sed -i 's/    timeout --signal=INT --kill-after=30s 920s docker run/    timeout --signal=INT --kill-after=30s 2400s docker run/' "$dir/start_sft_node.sh"
train="$dir/project/scripts/run_train_megatron.sh"
    # VIT_CKPT=0: no gradient checkpointing in the audio tower. The tower's ~4000 tiny
    # kernels per micro-batch (launch-bound, ~0.3 s of GPU idle on stage 0) double with
    # checkpointing (forward + recompute in backward); the uncheckpointed activations cost
    # a few GiB on the memory-capped first stage.
    if [[ "${VIT_CKPT:-1}" == 0 ]]; then
        sed -i 's/^  --vit_gradient_checkpointing true \\$/  --vit_gradient_checkpointing false \\/' "$train"
        grep -q "vit_gradient_checkpointing false" "$train" || { echo "VIT_CKPT sed did not apply" >&2; exit 2; }
    fi
    # SECComp=unconfined: drop Docker's default seccomp BPF filter, which runs on every
    # system call of every thread (each rank has ~300 threads and issues >20k ioctl
    # kernel launches per step). The daemon has seccomp on and the containers were
    # running with the default profile (SecurityOpt=[]), per the user's 12/02 lead.
    if [[ "${SECCOMP:-default}" == unconfined ]]; then
        sed -i 's/^timeout --signal=INT --kill-after=30s 2400s docker run --rm \\$/timeout --signal=INT --kill-after=30s 2400s docker run --rm --security-opt seccomp=unconfined \\/' "$dir/start_sft_node.sh"
        grep -q "seccomp=unconfined" "$dir/start_sft_node.sh" || { echo "SECCOMP sed did not apply" >&2; exit 2; }
    fi
    # SYS_NICE=1: give the container CAP_SYS_NICE. MThreads' MCCL troubleshooting guide: the
    # muMem host allocations MCCL prefers for intra-node shared memory need working NUMA support,
    # which Docker disables by default; without the capability MCCL falls back to /dev/shm.
    if [[ "${SYS_NICE:-0}" == 1 ]]; then
        sed -i 's/^\(timeout --signal=INT --kill-after=30s 2400s docker run --rm\) /\1 --cap-add SYS_NICE /' "$dir/start_sft_node.sh"
        grep -q -- "--cap-add SYS_NICE" "$dir/start_sft_node.sh" || { echo "SYS_NICE sed did not apply" >&2; exit 2; }
    fi
    # DL_WORKERS / DL_PREFETCH: dataloader parallelism. swift's megatron path encodes the
    # audio template on every epoch, and the 192-row fixture is cycled 2.67x per 512-sequence
    # step, so every micro-batch re-decodes the WAV and re-extracts mel features (~0.7 s of CPU
    # work per 8-sample batch). With the default 2 workers that work lands on the critical path:
    # trace r81 measured ~12.7 s of GPU idle per step on BOTH stages, all of it inside
    # DataLoader.__next__ / feature extraction.
    if [[ -n "${DL_WORKERS:-}" || -n "${DL_PREFETCH:-}" ]]; then
        python3 - "$dir/project/scripts/run_train_megatron.sh" "${DL_WORKERS:-}" "${DL_PREFETCH:-}" <<'PY'
import re
import sys

path, workers, prefetch = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
if workers:
    text, n = re.subn(r"^\s*--dataloader_num_workers .*$", lambda m: "  --dataloader_num_workers " + workers + " \\", text, count=1, flags=re.M)
    assert n == 1, "dataloader_num_workers line not found"
if prefetch:
    text, n = re.subn(
        r"^\s*--dataloader_num_workers .*$",
        lambda m: m.group(0) + "\n --dataloader_prefetch_factor " + prefetch + " \\",
        text,
        count=1,
        flags=re.M,
    )
    assert n == 1, "dataloader_num_workers line not found for prefetch"
open(path, "w").write(text)
PY
        grep -q -- "--dataloader_num_workers ${DL_WORKERS:-2}" "$dir/project/scripts/run_train_megatron.sh" || { echo "DL_WORKERS sed did not apply" >&2; exit 2; }
        if [[ -n "${DL_PREFETCH:-}" ]]; then grep -q -- "--dataloader_prefetch_factor ${DL_PREFETCH}" "$dir/project/scripts/run_train_megatron.sh" || { echo "DL_PREFETCH sed did not apply" >&2; exit 2; }; fi
    fi
    # VP_LAYOUT: explicit interleaved pipeline layout (megatron --pipeline_model_parallel_layout).
    # Keeps the layers-per-rank of the current LAYOUT but splits each rank into two virtual
    # chunks, so the cross-node dependency hops are shorter (8/10 vs 18 layers on stage 0 and
    # 12/18 vs 30 on stage 1). Used to test whether the ~170 ms/micro-batch pipeline wait that
    # trace r81 measured shrinks with finer-grained scheduling. Removes the first/last layer
    # overrides, which conflict with an explicit layout.
    if [[ -n "${VP_LAYOUT:-}" ]]; then
        python3 - "$dir/project/scripts/run_train_megatron.sh" "$VP_LAYOUT" <<'PY'
import re
import sys

path, layout = sys.argv[1], sys.argv[2]
lines = open(path).read().split("\n")
out = [ln for ln in lines if not re.match(r"^\s*--decoder_(first|last)_pipeline_num_layers ", ln)]
idx = next(i for i, ln in enumerate(out) if re.match(r'^\s*--pipeline_model_parallel_size ', ln))
out.insert(idx + 1, f'  --pipeline_model_parallel_layout "{layout}" \\')
open(path, "w").write("\n".join(out))
PY
        grep -q -- "--pipeline_model_parallel_layout" "$dir/project/scripts/run_train_megatron.sh" || { echo "VP_LAYOUT insert did not apply" >&2; exit 2; }
    fi
    # OVERLAP_P2P=1: let Megatron issue the inter-stage send/recv ahead of the compute
    # (--overlap_p2p_comm, requires --batch_p2p_comm false; Megatron only allows it with
    # virtual pipeline stages, so use it together with VP_LAYOUT). Targets the ~170 ms/micro-batch
    # pipeline wait measured in trace r81.
    if [[ "${OVERLAP_P2P:-0}" == 1 ]]; then
        python3 - "$dir/project/scripts/run_train_megatron.sh" <<'PY'
import re
import sys

path = sys.argv[1]
text = open(path).read()
if "--overlap_p2p_comm" not in text:
    text, n = re.subn(
        r"^(\s*--overlap_grad_reduce \S+ \\)$",
        r"\1\n  --overlap_p2p_comm true \\\n  --batch_p2p_comm false \\",
        text,
        count=1,
        flags=re.M,
    )
    assert n == 1, "overlap_grad_reduce line not found"
    open(path, "w").write(text)
PY
        grep -q -- "--overlap_p2p_comm true" "$dir/project/scripts/run_train_megatron.sh" || { echo "OVERLAP_P2P insert did not apply" >&2; exit 2; }
        grep -q -- "--batch_p2p_comm false" "$dir/project/scripts/run_train_megatron.sh" || { echo "batch_p2p_comm insert did not apply" >&2; exit 2; }
        if ! grep -q "QWEN_P2P_DICT=1" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_P2P_DICT=1/" "$dir/project/scripts/run_train_megatron.sh"
        fi
        grep -q "QWEN_P2P_DICT=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "QWEN_P2P_DICT export did not apply" >&2; exit 2; }
        # Diagnostics for the overlap deadlock: per-rank p2p frame trace and stack dumps.
        if ! grep -q "QWEN_TCP_TRACE=1" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_TCP_TRACE=${P2P_TRACE:-0}\nexport QWEN_FAULTHANDLER=1/" "$dir/project/scripts/run_train_megatron.sh"
        fi
        # The overlap schedule prefetches several micro-batches per peer; the transport rings
        # must be at least as deep or the receiver thread stalls on a busy device slot and both
        # sides deadlock (r197-r199: stage 0 posted 5 sends, stage 1 never got past its 2nd recv
        # with the default ring=4 / dev_ring=2).
        if [[ -n "${P2P_RING:-}" ]] && ! grep -q "QWEN_TCP_RING=" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_TCP_RING=${P2P_RING}\nexport QWEN_TCP_DEV_RING=${P2P_DEV_RING:-2}/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "QWEN_TCP_RING=${P2P_RING}" "$dir/project/scripts/run_train_megatron.sh" || { echo "P2P_RING env did not apply" >&2; exit 2; }
        fi
        cp "$src"/qwen_gloo_p2p.py "$dir/project/scripts/qwen_gloo_p2p.py"
    fi
    # FP8=1: fp8 training (swift --fp8_format, e4m3 by default; FP8_RECIPE selects the
    # scaling recipe). Measured on S5000: fp8 GEMM 715 TFLOP/s vs bf16 376, i.e. the only
    # lever that can move MFU by >20% without kernel work. Precision change -- must be
    # reported separately from the bf16 numbers (loss needs to be re-checked).
    if [[ "${FP8:-0}" == 1 ]]; then
        python3 - "$dir/project/scripts/run_train_megatron.sh" "${FP8_FORMAT:-e4m3}" "${FP8_RECIPE:-}" <<'PY'
import re
import sys

path, fmt, recipe = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
assert "--fp8_format" not in text, "fp8 already configured"
extra = f'  --fp8_format {fmt} \\\n'
if recipe:
    extra += f'  --fp8_recipe {recipe} \\\n'
text, n = re.subn(r"^(\s*--torch_dtype \S+ \\)$", lambda m: m.group(0) + "\n" + extra.rstrip("\n"), text, count=1, flags=re.M)
assert n == 1, "--torch_dtype line not found"
open(path, "w").write(text)
PY
        grep -q -- "--fp8_format" "$dir/project/scripts/run_train_megatron.sh" || { echo "FP8 insert did not apply" >&2; exit 2; }
    fi
    # ZERO_BUBBLE=1: MUSA titan's zero-bubble pipeline schedule (zbb_light). It defers the
    # weight-gradient GEMMs into a "W" phase and replaces Megatron's
    # get_forward_backward_func, so the pipeline idle measured in trace r81 (8-10% median on
    # both stages) can be filled with real work. patch_megatron() asserts that no megatron
    # module is imported yet, hence the insertion at the very top of sft_main.py.
    if [[ "${ZERO_BUBBLE:-0}" == 1 ]]; then
        python3 - "$dir/project/scripts/sft_main.py" <<'PY'
import sys

path = sys.argv[1]
text = open(path).read()
marker = "import s5000_megatron_callback"
assert marker in text, "sft_main.py: s5000_megatron_callback import not found"
snippet = (
    "import os as _os\n"
    "if _os.environ.get(\"ENABLE_ZERO_BUBBLE\", \"0\") == \"1\":\n"
    "    from musa_titan.megatron.zbb_light import patch_megatron as _zbpp_patch\n"
    "    _zbpp_patch()\n"
)
text = text.replace(marker, snippet + marker, 1)
open(path, "w").write(text)
PY
        grep -q "_zbpp_patch" "$dir/project/scripts/sft_main.py" || { echo "ZERO_BUBBLE insert did not apply" >&2; exit 2; }
        if ! grep -q "ENABLE_ZERO_BUBBLE=1" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export PYTHONUNBUFFERED=1\$/export PYTHONUNBUFFERED=1\nexport ENABLE_ZERO_BUBBLE=1/" "$dir/project/scripts/run_train_megatron.sh"
        fi
        grep -q "export ENABLE_ZERO_BUBBLE=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "ENABLE_ZERO_BUBBLE export did not apply" >&2; exit 2; }
    fi
    # TE_FUSER=1: switch the MoE experts to TransformerEngine's OperationFuser path with a
    # single stacked grouped weight (--moe_single_grouped_weight). Two reasons: (a) the fused
    # path issues far fewer kernels per layer; (b) stacked [G, out, in] weights are what
    # torch._grouped_mm needs (TE's default layout is one parameter per expert, weight0..weightN,
    # which cannot be passed to a batched GEMM without a per-step 500 MB copy).
    if [[ "${TE_FUSER:-0}" != 0 ]]; then
        python3 - "$dir/project/scripts/run_train_megatron.sh" "${TE_FUSER}" <<'PY'
import json
import re
import sys

path, mode = sys.argv[1], sys.argv[2]
text = open(path).read()
want = {"use_transformer_engine_op_fuser": True}
if mode == "1":
    want["moe_single_grouped_weight"] = True      # requires TE >= 2.14 (2.13 rejects it, see r103)
m = re.search(r"--megatron_extra_kwargs '([^']*)'", text)
if m:
    cfg = json.loads(m.group(1))
    cfg.update(want)
    text = text[:m.start(1)] + json.dumps(cfg) + text[m.end(1):]
else:
    text = text.replace(
        "  --moe_grouped_gemm true \\",
        "  --moe_grouped_gemm true \\\n  --megatron_extra_kwargs '" + json.dumps(want) + "' \\",
        1,
    )
open(path, "w").write(text)
PY
        grep -q "use_transformer_engine_op_fuser" "$dir/project/scripts/run_train_megatron.sh" || { echo "op fuser insert did not apply" >&2; exit 2; }
    fi
    # TITAN_PATCH=1: import musa_titan.megatron without changing anything else. That module
    # installs the MUSA-specific Megatron patches for core_v0.19.0 (fused bias+swiglu,
    # dot_product_attention, rotary, linear_with_grad_accumulation_and_async_allreduce,
    # p2p_communication, arguments defaults, plus opt-in moe_utils via USE_MUSA_MOE=1).
    # Our previous runs never imported it, so they ran stock Megatron kernels.
    if [[ "${TITAN_PATCH:-0}" == 1 ]]; then
        python3 - "$dir/project/scripts/sft_main.py" "$dir/project/scripts/run_train_megatron.sh" "${USE_MUSA_MOE:-0}" <<'PY'
import sys

sft, train, musa_moe = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(sft).read()
marker = "import s5000_megatron_callback"
assert marker in text, "sft_main.py: s5000_megatron_callback import not found"
snippet = (
    "import os as _os\n"
    "if _os.environ.get(\"TITAN_PATCH\", \"0\") == \"1\":\n"
    "    import musa_titan.megatron  # MUSA-specific Megatron patches (must precede megatron imports)\n"
)
if "musa_titan.megatron" not in text:
    text = text.replace(marker, snippet + marker, 1)
    open(sft, "w").write(text)
t = open(train).read()
if "TITAN_PATCH=1" not in t:
    extra = "export TITAN_PATCH=1\n"
    if musa_moe == "1":
        extra += "export USE_MUSA_MOE=1\n"
    t = t.replace(
        "export PYTHONUNBUFFERED=1",
        "export PYTHONUNBUFFERED=1\n" + extra + "export PYTHONPATH=/home/megatron-musa-titan:${PYTHONPATH:-}",
        1,
    )
open(train, "w").write(t)
PY
        grep -q "musa_titan.megatron" "$dir/project/scripts/sft_main.py" || { echo "TITAN_PATCH import did not apply" >&2; exit 2; }
        grep -q "export TITAN_PATCH=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "TITAN_PATCH export did not apply" >&2; exit 2; }
    fi
    # DEEPEP_ACE=1: switch the MoE token dispatcher to MUSA titan's DeepEP-over-ACE backend.
    # musa_titan.megatron installs MUSA patches for core_v0.19.0 (same commit as this stack) and
    # imports the dispatcher when USE_DEEPEP_ACE=1; DeepEP's dispatch/combine are asynchronous, so
    # the per-layer tokens_per_expert host sync (12.2 ms per layer, measured) disappears.
    # The import must run before any other megatron import, hence the top-of-file insertion.
    if [[ "${DEEPEP_ACE:-0}" == 1 ]]; then
        python3 - "$dir/project/scripts/sft_main.py" "$dir/project/scripts/run_train_megatron.sh" <<'PY'
import re
import sys

sft, train = sys.argv[1], sys.argv[2]
text = open(sft).read()
marker = "import s5000_megatron_callback"
assert marker in text, "sft_main.py: s5000_megatron_callback import not found"
snippet = (
    "import os as _os\n"
    "if _os.environ.get(\"USE_DEEPEP_ACE\", \"0\") == \"1\":\n"
    "    import musa_titan.megatron  # installs the MUSA Megatron patches + DeepEP-ACE dispatcher\n"
)
if "musa_titan.megatron" not in text:
    text = text.replace(marker, snippet + marker, 1)
    open(sft, "w").write(text)

t = open(train).read()
if "USE_DEEPEP_ACE=1" not in t:
    t = t.replace(
        "export PYTHONUNBUFFERED=1",
        "export PYTHONUNBUFFERED=1\nexport USE_DEEPEP_ACE=1\n"
        "export PYTHONPATH=/home/megatron-musa-titan:${PYTHONPATH:-}",
        1,
    )
if "moe_flex_dispatcher_backend" not in t:
    t, n = re.subn(
        r"DISPATCHER_ARGS=\(--moe_token_dispatcher_type \"\$\{SFT_QWEN_DISPATCHER:-alltoall\}\"\)",
        'DISPATCHER_ARGS=(--moe_token_dispatcher_type "${SFT_QWEN_DISPATCHER:-flex}" '
        '--megatron_extra_kwargs \'{"variable_seq_lengths":false,"moe_flex_dispatcher_backend":"deepep"}\')',
        t,
        count=1,
    )
    assert n == 1, "DISPATCHER_ARGS line not found"
open(train, "w").write(t)
PY
        grep -q "musa_titan.megatron" "$dir/project/scripts/sft_main.py" || { echo "DEEPEP_ACE import did not apply" >&2; exit 2; }
        grep -q "USE_DEEPEP_ACE=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "USE_DEEPEP_ACE export did not apply" >&2; exit 2; }
        grep -q "moe_flex_dispatcher_backend" "$dir/project/scripts/run_train_megatron.sh" || { echo "flex backend arg did not apply" >&2; exit 2; }
    fi
    cp "$src"/container_sft_pp.sh "$dir/container_sft.sh"   # start_sft_node.sh execs container_sft.sh by name
    # The docker -e allowlist in start_sft_node.sh hardcodes the dispatcher default; make it take
    # the launcher's value so DISPATCHER=alltoall actually reaches the container (r219: it did not,
    # the staged script ran with SFT_QWEN_DISPATCHER empty and fell back to allgather).
    sed -i 's/-e SFT_QWEN_DISPATCHER="\${SFT_QWEN_DISPATCHER:-alltoall}"/-e SFT_QWEN_DISPATCHER="\${SFT_QWEN_DISPATCHER:-allgather}"/' "$dir/start_sft_node.sh"
    # FIXTURE=<dir under fixtures/>: which dataset to train on. The default is the 8192-token
    # fixture; qwen16k is the same speech played twice (16384 tokens, 11.1% supervised), built by
    # source/make_fixture_16k.py for the longer-sequence experiment (Megatron forces
    # micro_batch_size=1 on the fixed-length path, so sequence length is the way to feed the
    # experts more tokens per call).
    if [[ -n "${FIXTURE:-}" ]]; then
        sed -i "s#fixtures/qwen/#fixtures/${FIXTURE}/#g" "$dir/container_sft.sh"
        grep -q "fixtures/${FIXTURE}/train.jsonl" "$dir/container_sft.sh" || { echo "FIXTURE rewrite did not apply" >&2; exit 2; }
        [[ -f "$root/fixtures/${FIXTURE}/manifest.json" ]] || { echo "fixture $root/fixtures/${FIXTURE}/manifest.json missing" >&2; exit 2; }
    fi
    cp "$src"/qwen_opt_permute_reuse.py "$dir/project/scripts/qwen_permute_reuse.py"
    cp "$src"/qwen_gloo_p2p.py "$src"/qwen_tcp_p2p.py "$src"/qwen_windowed_moe.py "$src"/qwen_no_core_attn_recompute.py "$src"/qwen_cpu_pin.py "$src"/qwen_compile.py "$dir/project/scripts/"
    if [[ "$SKIP_RANK1" == 1 ]]; then cp "$src"/qwen_skip_rank1.py "$dir/project/scripts/qwen_skip_rank1.py"; fi
    if [[ "$QWEN_MEMPROFILE" == 1 ]]; then cp "$src"/qwen_memprofile.py "$dir/project/scripts/"; fi
    sed -i '/patch_megatron_logits.install()/a\    from qwen_permute_reuse import install\n    install(fused=True)' "$dir/project/scripts/sft_main.py"
    sed -i 's/^    install(fused=True)$/    install(fused=True)\n    from qwen_gloo_p2p import install as install_gloo_p2p\n    from qwen_tcp_p2p import install as install_tcp_p2p\n    from qwen_windowed_moe import install as install_windowed_moe\n    from qwen_compile import install as install_compile\n    install_compile()\n    from qwen_no_core_attn_recompute import install as install_no_core_attn_recompute\n    from qwen_cpu_pin import install as install_cpu_pin\n    install_cpu_pin()\n    install_tcp_p2p()\n    install_gloo_p2p()\n    install_windowed_moe()\n    install_no_core_attn_recompute()\n    try:\n        from qwen_skip_rank1 import install as install_skip_rank1\n    except ImportError:\n        install_skip_rank1 = None\n    if install_skip_rank1 is not None:\n        install_skip_rank1()\n    if __import__("os").environ.get("QWEN_MEMPROFILE") == "1":\n        from qwen_memprofile import install as install_memprofile\n        install_memprofile()/' "$dir/project/scripts/sft_main.py"
    train="$dir/project/scripts/run_train_megatron.sh"
    # DEEPGEMM=1: the MoE experts on DeepGEMM's grouped GEMMs, which take the per-expert row counts
    # from device memory, with Triton kernels for permute / unpermute / SwiGLU: no counts.cpu() per
    # layer (qwen_deepgemm_moe.py). DG_MARGIN sets the row-capacity margin (default 1.25). Evidence
    # that it is in use: "QWEN_DEEPGEMM active" and one "QWEN_DEEPGEMM calls=..." line per step.
    cp "$src"/qwen_deepgemm_moe.py "$dir/project/scripts/qwen_deepgemm_moe.py"
    sed -i 's/^    install_no_core_attn_recompute()$/    install_no_core_attn_recompute()\n    if __import__("os").environ.get("QWEN_DEEPGEMM") == "1":\n        from qwen_deepgemm_moe import install as install_deepgemm_moe\n        install_deepgemm_moe()/' "$dir/project/scripts/sft_main.py"
    grep -q "install_deepgemm_moe()" "$dir/project/scripts/sft_main.py" || { echo "DEEPGEMM install sed did not apply" >&2; exit 2; }
    if [[ "${DEEPGEMM:-0}" == 1 ]]; then
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_DEEPGEMM=1/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "export QWEN_DEEPGEMM=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "DEEPGEMM env did not apply" >&2; exit 2; }
        # DG_TRACE=1: one timestamped line per MoE layer on rank 0; DG_TIMING=1: also a
        # synchronisation and the ms of every stage (perturbs what it measures). Rank 0 only.
        for kv in "DG_TRACE:QWEN_DEEPGEMM_TRACE" "DG_TIMING:QWEN_DEEPGEMM_TIMING"; do
            k="${kv%%:*}"; v="${kv##*:}"
            if [[ "${!k:-0}" == 1 ]]; then
                sed -i "s/^export QWEN_DEEPGEMM=1$/export QWEN_DEEPGEMM=1\nexport ${v}=1/" "$dir/project/scripts/run_train_megatron.sh"
                grep -q "export ${v}=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "${k} env did not apply" >&2; exit 2; }
            fi
        done
        # DG_TRACE_RANKS=0,4,8: which ranks the trace / timing print on (default rank 0 only)
        if [[ -n "${DG_TRACE_RANKS:-}" ]]; then
            sed -i "s/^export QWEN_DEEPGEMM_TRACE=1$/export QWEN_DEEPGEMM_TRACE=1\nexport QWEN_DEEPGEMM_TRACE_RANKS=${DG_TRACE_RANKS}/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "export QWEN_DEEPGEMM_TRACE_RANKS=${DG_TRACE_RANKS}" "$dir/project/scripts/run_train_megatron.sh" || { echo "DG_TRACE_RANKS env did not apply" >&2; exit 2; }
        fi
        # DG_RECOMP=first (default) | all | none: rebuild the fc1 output in backward, trading one
        # GEMM per layer call for half the resident MoE activations. The first pipeline stage is
        # the memory-tight one (r261: step 1 passed, step 2 ran out of memory) and has spare time
        # (18 layers against 30), so it recomputes; the last stage is the bottleneck and does not.
        dg_recomp="${DG_RECOMP:-first}"
        if [[ "$dg_recomp" == all || ( "$dg_recomp" == first && "$NODE_RANK" == 0 ) ]]; then
            sed -i "s/^export QWEN_DEEPGEMM=1$/export QWEN_DEEPGEMM=1\nexport QWEN_DEEPGEMM_RECOMP_FC1=1/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "export QWEN_DEEPGEMM_RECOMP_FC1=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "DG_RECOMP env did not apply" >&2; exit 2; }
        fi
        if [[ -n "${DG_MARGIN:-}" ]]; then
            sed -i "s/^export QWEN_DEEPGEMM=1$/export QWEN_DEEPGEMM=1\nexport QWEN_DEEPGEMM_CAP_MARGIN=${DG_MARGIN}/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "export QWEN_DEEPGEMM_CAP_MARGIN=${DG_MARGIN}" "$dir/project/scripts/run_train_megatron.sh" || { echo "DG_MARGIN env did not apply" >&2; exit 2; }
        fi
    fi
    # OFFLOAD=1: optimizer states on CPU (Megatron --optimizer_cpu_offload, optional
    # --optimizer_offload-fraction OFFLOAD_FRACTION). Frees ~0.6 GB per expert layer per
    # rank on the GPU (fp32 master + moments) so stage 0 can hold more layers without
    # recompute; costs a CPU optimizer step at the end of each step.
    if [[ "${OFFLOAD:-0}" == 1 ]]; then
        sed -i 's/^  --overlap_grad_reduce false \\$/  --overlap_grad_reduce false \\\n  --optimizer_cpu_offload true \\\n  --optimizer_offload_fraction '"${OFFLOAD_FRACTION:-1.0}"' \\/' "$train"
        grep -q "optimizer_cpu_offload" "$train" || { echo "OFFLOAD sed did not apply" >&2; exit 2; }
    fi
    sed -i 's/^  --pipeline_model_parallel_size 1 \\$/  --pipeline_model_parallel_size "$PP" \\/' "$train"
    sed -i 's/^export S5000_PP=1$/export S5000_PP="${PP:-1}"/' "$train"
    sed -i 's/^  EXP_AVG_DTYPE="${EXP_AVG_DTYPE:-fp32}"$/  EXP_AVG_DTYPE="${EXP_AVG_DTYPE:-bf16}"/; s/^  EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-fp32}"$/  EXP_AVG_SQ_DTYPE="${EXP_AVG_SQ_DTYPE:-bf16}"/; s/^  export S5000_MOMENTUM="${EXP_AVG_DTYPE:-fp32}"$/  export S5000_MOMENTUM="${EXP_AVG_DTYPE:-bf16}"/' "$train"
    case "$RECOMP" in
        none)      sed -i '/^  --recompute_granularity full \\/d; /^  --recompute_method uniform \\/d; /^  --recompute_num_layers 1 \\/d' "$train" ;;
        selective) sed -i 's/^  --recompute_granularity full \\$/  --recompute_granularity selective \\/; /^  --recompute_method uniform \\/d; /^  --recompute_num_layers 1 \\/d' "$train" ;;
        moe)       sed -i 's/^  --recompute_granularity full \\$/  --recompute_granularity selective \\\n  --recompute_modules core_attn moe \\/; /^  --recompute_method uniform \\/d; /^  --recompute_num_layers 1 \\/d' "$train" ;;
        full) ;;
        *) echo "Unknown RECOMP $RECOMP" >&2; exit 2 ;;
    esac
    # Stage 0 carries the embeddings and the audio tower (and holds pp-rank in-flight micro-batches);
    # middle totals must divide by the number of middle stages.
    case "$LAYOUT" in
        even) ;;
        uneven)  sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 10 \\\n  --decoder_last_pipeline_num_layers 12 \\/' "$train" ;;   # PP4: 10/13/13/12
        uneven2) sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 20 \\\n  --decoder_last_pipeline_num_layers 28 \\/' "$train" ;;   # PP2: 20/28 (stage 0 recomputes half its micro-batches; stage 1 holds 1 in flight and never recomputes)
        uneven3) sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 18 \\\n  --decoder_last_pipeline_num_layers 30 \\/' "$train" ;;   # PP2: 18/30, both stages without MoE recompute (stage 0: 2 in flight x 1.74 GiB/layer fits)
        uneven4) sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 21 \\\n  --decoder_last_pipeline_num_layers 27 \\/' "$train" ;;   # PP2: 21/27, stage 0 windowed MoE recompute (T0 ~ T1 when recompute costs ~12-18 ms/layer)
        uneven5) sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 19 \\\n  --decoder_last_pipeline_num_layers 29 \\/' "$train" ;;   # PP2: 19/29, no recompute on either stage (stage 0 ~72 GiB; 20/28 OOMs at step-2 compile)
        uneven6) sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 16 \\\n  --decoder_last_pipeline_num_layers 32 \\/' "$train" ;;   # PP2: 16/32, stage 0 without audio-tower checkpointing (VIT_CKPT=0) needs ~3 GiB more
        pp4_8)   sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 8 \\\n  --decoder_last_pipeline_num_layers 12 \\/' "$train" ;;   # PP4: 8/14/14/12; in-flight is 4/3/2/1, so stage 0 (tower) and stage 1 recompute their oldest micro-batch (MOE_MAX_STAGE=1)
        pp4_3)   sed -i 's/^  --pipeline_model_parallel_size "\$PP" \\$/  --pipeline_model_parallel_size "$PP" \\\n  --decoder_first_pipeline_num_layers 3 \\\n  --decoder_last_pipeline_num_layers 15 \\/' "$train" ;;   # PP4: 3/15/15/15; stage 0 is almost only the audio tower, stages 1 and 2 recompute
        *) echo "Unknown LAYOUT $LAYOUT" >&2; exit 2 ;;
    esac
    # moe_router_dtype none (= input dtype, bf16) makes the expert combine run in bf16 instead of
    # fp32: halves the combine ReduceScatter bytes and removes a 512 MiB/layer fp32 cast, at the
    # cost of bf16 routing weights and a bf16 cross-rank expert sum (numerics change).
    if [[ "$ROUTER_DTYPE" == bf16 ]]; then
        sed -i 's/^  --moe_aux_loss_coeff 0 \\$/  --moe_aux_loss_coeff 0 \\\n  --moe_router_dtype none \\/' "$train"
    fi
    # PARAM_GATHER=1 + BUCKET_ALL_STAGES=1: --overlap_param_gather true with per-layer buckets on EVERY
    # pipeline stage (Megatron disables bucketing for pp_rank > 0, leaving each stage with one
    # exposed whole-buffer All-Gather + ReduceScatter per step: 0.75 s on stage 0, 0.9 s on stage 1).
    if [[ "${PARAM_GATHER:-0}" == 1 ]]; then
        sed -i 's/--overlap_param_gather false/--overlap_param_gather true/' "$train"
    fi
    if [[ "${BUCKET_ALL_STAGES:-0}" == 1 ]]; then
        cp "$src"/qwen_ddp_buckets.py "$dir/project/scripts/"
        sed -i 's/^    install_windowed_moe()$/    install_windowed_moe()\n    from qwen_ddp_buckets import install as install_ddp_buckets\n    install_ddp_buckets()/' "$dir/project/scripts/sft_main.py"
    fi
    # ACE=1: route the expert-DP2 parameter All-Gather / gradient ReduceScatter through the
    # copy engine (qwen_ace_sync, as in the single-node aceparamgrad2 candidate: +5% there).
    if [[ "${ACE:-0}" == 1 ]]; then
        cp "$src"/qwen_ddp_buckets.py "$src"/qwen_ace_sync.py "$dir/project/scripts/"
        sed -i 's/^    install_windowed_moe()$/    install_windowed_moe()\n    from qwen_ddp_buckets import install as install_ddp_buckets\n    from qwen_ace_sync import install as install_ace_sync\n    install_ddp_buckets()\n    install_ace_sync()/' "$dir/project/scripts/sft_main.py"
        sed -i 's/--overlap_param_gather false/--overlap_param_gather true/; s/--overlap_grad_reduce false/--overlap_grad_reduce true/' "$train"
        sed -i 's/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_DDP_BUCKET_SIZE=160000000\nexport QWEN_ACE_GRAD=1\nexport QWEN_GRAD_COPY=0/' "$train"

    fi
    # PAD_MOE=1: capacity-padded MoE dispatch (qwen_pad_moe.py). The experts run on a layout whose
    # per-expert sizes are known on the host from the previous call, so TE keeps its grouped GEMM
    # and the per-layer tokens_per_expert host sync disappears (measured gain: 12.2 ms per layer,
    # cost: a few percent extra GEMM work plus the padded permutation).
    if [[ "${PAD_MOE:-0}" == 1 ]]; then
        cp "$src"/qwen_pad_moe.py "$src"/qwen_pad_kernel.py "$dir/project/scripts/"
        sed -i 's/^    install_windowed_moe()$/    install_windowed_moe()\n    from qwen_pad_moe import install as install_pad_moe\n    install_pad_moe()/' "$dir/project/scripts/sft_main.py"
        grep -q "install_pad_moe" "$dir/project/scripts/sft_main.py" || { echo "PAD_MOE import did not apply" >&2; exit 2; }
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_PAD_MOE=1\nexport QWEN_PAD_MOE_MEMLOG=1\nexport QWEN_PAD_MOE_TIMERS=1\nexport QWEN_PAD_MOE_MPS=\${MB_PER_RANK}\nexport QWEN_PAD_MOE_REFRESH=\${PAD_REFRESH:-64}/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "QWEN_PAD_MOE=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "PAD_MOE env did not apply" >&2; exit 2; }
    fi
# DEV_MOE=1: remove the per-layer tokens_per_expert host sync. Counts stay on the device, the
# fused permute gets a static upper bound, and the expert GEMMs run through torch._grouped_mm
# with a device-side cumulative offset (see source/qwen_dev_moe.py; single-GPU equivalence and
# the bf16 5.63 ms fwd+bwd are in docs/优化实验记录.md).
if [[ "${DEV_MOE:-0}" == 1 ]]; then
    cp "$src"/qwen_dev_moe.py "$dir/project/scripts/qwen_dev_moe.py"
    sed -i 's/^    install_windowed_moe()$/    install_windowed_moe()\n    from qwen_dev_moe import install as install_dev_moe\n    install_dev_moe()/' "$dir/project/scripts/sft_main.py"
    grep -q "install_dev_moe" "$dir/project/scripts/sft_main.py" || { echo "DEV_MOE import did not apply" >&2; exit 2; }
    sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_DEV_MOE=1\nexport QWEN_DEV_MOE_SLACK=${SLACK:-1.00}\nexport QWEN_DEV_MOE_MARGIN=2048\nexport QWEN_DEV_MOE_MEMLOG=1\nexport QWEN_DEV_MOE_TIMERS=${TIMERS:-0}\nexport QWEN_DEV_MOE_ANOMALY=${ANOMALY:-0}\nexport PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True/" "$dir/project/scripts/run_train_megatron.sh"
    grep -q "QWEN_DEV_MOE=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "DEV_MOE env did not apply" >&2; exit 2; }
fi
    # P2P_DICT=1: make the p2p patch return Megatron's per-operation dict shape
    # {send_next, recv_prev, send_prev, recv_next}. Required by --batch_p2p_comm false, which the
    # interleaved virtual-pipeline layout forces; the schedule pops handles by those names.
    if [[ "${P2P_DICT:-0}" == 1 ]]; then
        if ! grep -q "QWEN_P2P_DICT=1" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_P2P_DICT=1/" "$dir/project/scripts/run_train_megatron.sh"
        fi
        grep -q "QWEN_P2P_DICT=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "P2P_DICT env did not apply" >&2; exit 2; }
        if [[ "${P2P_DEBUG:-0}" == 1 ]]; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_GLOO_DEBUG=1/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "QWEN_GLOO_DEBUG=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "P2P_DEBUG env did not apply" >&2; exit 2; }
        fi
        if [[ -n "${P2P_RING:-}" ]]; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_TCP_RING=${P2P_RING}\nexport QWEN_TCP_DEV_RING=${P2P_DEV_RING:-2}/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "QWEN_TCP_RING=${P2P_RING}" "$dir/project/scripts/run_train_megatron.sh" || { echo "P2P_RING env did not apply" >&2; exit 2; }
        fi
        if [[ "${FAULTHANDLER:-0}" == 1 ]]; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_FAULTHANDLER=1/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "QWEN_FAULTHANDLER=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "FAULTHANDLER env did not apply" >&2; exit 2; }
        fi
        if [[ -n "${P2P_RING:-}" ]]; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_TCP_RING=${P2P_RING}\nexport QWEN_TCP_DEV_RING=${P2P_DEV_RING:-2}/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "QWEN_TCP_RING=${P2P_RING}" "$dir/project/scripts/run_train_megatron.sh" || { echo "P2P_RING env did not apply" >&2; exit 2; }
        fi
        if [[ "${FAULTHANDLER:-0}" == 1 ]]; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_FAULTHANDLER=1/" "$dir/project/scripts/run_train_megatron.sh"
            grep -q "QWEN_FAULTHANDLER=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "FAULTHANDLER env did not apply" >&2; exit 2; }
        fi
    fi
    # P2P_TRANSPORT=tcp|gloo at top level. It used to sit inside the P2P_DICT block, so a run that
    # asked for gloo without P2P_DICT silently ran on TCP (r234, r236, r238 all logged
    # "QWEN_TCP_P2P v2 active"); the transport is not a property of the handle shape.
    if [[ -n "${P2P_TRANSPORT:-}" ]]; then
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_P2P_TRANSPORT=${P2P_TRANSPORT}/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "export QWEN_P2P_TRANSPORT=${P2P_TRANSPORT}\$" "$dir/project/scripts/run_train_megatron.sh" || { echo "P2P_TRANSPORT env did not apply" >&2; exit 2; }
    fi
    # GLOO_STREAMS=1: one 2-rank gloo group per (pipeline pair, direction), so sends and receives
    # stop sharing one tag counter. The interleaved overlap schedule posts them in different
    # orders on the two ends during warm-up and r236 froze in step 1 with both nodes idle.
    if [[ "${GLOO_STREAMS:-0}" == 1 ]]; then
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_GLOO_STREAM_GROUPS=1/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "QWEN_GLOO_STREAM_GROUPS=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "GLOO_STREAMS env did not apply" >&2; exit 2; }
    fi
    # MOE_MAX_STAGE=N: with MOE_WINDOW, only pipeline stages 0..N recompute their oldest in-flight
    # micro-batch. On PP4 the default rule would also recompute 1/3 of stage 1 and 1/2 of stage 2,
    # which do not need the memory relief (2 in flight x 12 layers x 1.74 GiB is half the budget).
    if [[ -n "${MOE_MAX_STAGE:-}" ]]; then
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_MOE_RECOMPUTE_MAX_STAGE=${MOE_MAX_STAGE}/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "export QWEN_MOE_RECOMPUTE_MAX_STAGE=${MOE_MAX_STAGE}\$" "$dir/project/scripts/run_train_megatron.sh" || { echo "MOE_MAX_STAGE env did not apply" >&2; exit 2; }
    fi
    # TCP_RAILS=if1,if2,...: one 400 GbE port per local rank for the pipeline transport (rank lr
    # takes element lr mod n), used towards peers whose rail address is in the same /23 and
    # falling back to bond0 otherwise. Evidence it is in use: "QWEN_TCP_MESH rank r: ... rail=..."
    # and "peer:rail" in the same line. The eight ports are ens11np0..ens18np0 on every host.
    if [[ -n "${TCP_RAILS:-}" ]]; then
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_TCP_IFNAMES=${TCP_RAILS}/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "export QWEN_TCP_IFNAMES=" "$dir/project/scripts/run_train_megatron.sh" || { echo "TCP_RAILS env did not apply" >&2; exit 2; }
    fi
    # FAULTHANDLER=1 at top level (it used to be injected only under P2P_DICT/OVERLAP_P2P, and
    # nothing ever called install_faulthandler, so SIGUSR1 killed the workers instead of dumping).
    if [[ "${FAULTHANDLER:-0}" == 1 ]]; then
        if ! grep -q "QWEN_FAULTHANDLER=1" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_FAULTHANDLER=1/" "$dir/project/scripts/run_train_megatron.sh"
        fi
        grep -q "QWEN_FAULTHANDLER=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "FAULTHANDLER env did not apply" >&2; exit 2; }
        # Dumps go to the trial directory on the NFS, not the container's /tmp: r257's stacks were
        # lost with its container. dump_ranks.sh reads them from there.
        if ! grep -q "export QWEN_FAULTHANDLER_DIR=" "$dir/project/scripts/run_train_megatron.sh"; then
            sed -i "s/^export QWEN_FAULTHANDLER=1$/export QWEN_FAULTHANDLER=1\nexport QWEN_FAULTHANDLER_DIR=\/repro\/trials\/$TRIAL/" "$dir/project/scripts/run_train_megatron.sh"
        fi
        grep -q "export QWEN_FAULTHANDLER_DIR=/repro/trials/$TRIAL" "$dir/project/scripts/run_train_megatron.sh" || { echo "FAULTHANDLER_DIR env did not apply" >&2; exit 2; }
    fi
    # HOST_LEAD=1: measure whether the GPU is busy or idle while the host blocks in counts.cpu()
    # (qwen_host_lead.py). Diagnostic only.
    if [[ "${HOST_LEAD:-0}" == 1 ]]; then
        cp "$src"/qwen_host_lead.py "$dir/project/scripts/qwen_host_lead.py"
        # Install after every dispatch patch (pad_moe replaces dispatch_postprocess too), so the
        # probe wraps whatever dispatch is actually in effect.
        sed -i 's/^    install_pad_moe()$/    install_pad_moe()\n    from qwen_host_lead import install as install_host_lead\n    install_host_lead()/' "$dir/project/scripts/sft_main.py"
        sed -i 's/^    install_gloo_p2p()$/    install_gloo_p2p()\n    from qwen_host_lead import install as install_host_lead\n    install_host_lead()/' "$dir/project/scripts/sft_main.py"
        n=$(grep -c "install_host_lead()" "$dir/project/scripts/sft_main.py")
        [[ "$n" == 1 ]] || { echo "HOST_LEAD import applied $n times (need exactly 1)" >&2; exit 2; }
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_HOST_LEAD=1/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "QWEN_HOST_LEAD=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "HOST_LEAD env did not apply" >&2; exit 2; }
    fi    # MBS=<n>: micro_batch_size n (samples per micro-batch). The global batch stays at
    # MB_PER_RANK * mbs * world, so a bigger micro-batch means fewer micro-batches per step and
    # each expert call sees n x more tokens: the expert weights (the dominant DRAM traffic on this
    # bandwidth-bound model, 96.6% DRAM at baseline) are read once per call instead of n times.
    # Costs activation memory: n x the per-micro-batch activations.
    if [[ -n "${MBS:-}" ]]; then
        python3 - "$dir/project/scripts/run_train_megatron.sh" "$MBS" "$MB_PER_RANK" <<'PY'
import sys

path, mbs, mb_per_rank = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
text = open(path).read()
text = text.replace('MICRO_BATCH="${MICRO_BATCH:-1}"', f'MICRO_BATCH="${{MICRO_BATCH:-{mbs}}}"')
open(path, "w").write(text)
PY
        grep -q "MICRO_BATCH:-${MBS}" "$dir/project/scripts/run_train_megatron.sh" || { echo "MBS insert did not apply" >&2; exit 2; }
        export QWEN_MICROBATCHES_PER_STEP=$(( MB_PER_RANK / MBS ))
    fi
    # SEQ_LEN=<n>: sequence length n (S5000_SEQ_LEN and --max_length). Megatron forces
    # micro_batch_size=1 on the fixed-length path (training/arguments.py:546: "to increase compute
    # per micro batch increase the sequence length"), so a longer sequence is the supported way to
    # put more tokens in front of each expert call and read the expert weights (the dominant DRAM
    # traffic: 96.6% at baseline) fewer times per token. PACKING=1 packs several samples into one
    # window (--packing true), which a length above one sample needs.
    if [[ -n "${SEQ_LEN:-}" ]]; then
        export S5000_SEQ_LEN="$SEQ_LEN"
        sed -i "s/^  --max_length \"\$S5000_SEQ_LEN\" \\\\$/  --max_length \"\$S5000_SEQ_LEN\" \\\\/" "$dir/project/scripts/run_train_megatron.sh"
        if [[ "${PACKING:-0}" == 1 ]]; then
            sed -i 's/^  --packing false \\/  --packing true \\/' "$dir/project/scripts/run_train_megatron.sh"
            grep -q -- "--packing true" "$dir/project/scripts/run_train_megatron.sh" || { echo "PACKING insert did not apply" >&2; exit 2; }
        fi
    fi
    # EP_SYNC=1: EP-group barrier before each MoE dispatch (qwen_ep_sync.py). Diagnostic: moves the
    # collective wait into a barrier to test whether the ranks arrive desynchronised.
    if [[ "${EP_SYNC:-0}" == 1 ]]; then
        cp "$src"/qwen_ep_sync.py "$dir/project/scripts/qwen_ep_sync.py"
        sed -i 's/^    install_pad_moe()$/    install_pad_moe()\n    from qwen_ep_sync import install as install_ep_sync\n    install_ep_sync()/' "$dir/project/scripts/sft_main.py"
        if ! grep -q "install_ep_sync" "$dir/project/scripts/sft_main.py"; then
            sed -i 's/^    install_gloo_p2p()$/    install_gloo_p2p()\n    from qwen_ep_sync import install as install_ep_sync\n    install_ep_sync()/' "$dir/project/scripts/sft_main.py"
        fi
        n=$(grep -c "install_ep_sync()" "$dir/project/scripts/sft_main.py")
        [[ "$n" == 1 ]] || { echo "EP_SYNC import applied $n times (need exactly 1)" >&2; exit 2; }
        sed -i "s/^export PYTHONUNBUFFERED=1$/export PYTHONUNBUFFERED=1\nexport QWEN_EP_SYNC=1/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q "QWEN_EP_SYNC=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "EP_SYNC env did not apply" >&2; exit 2; }
    fi
    # ETP=<n>: expert tensor parallel size (--expert_tensor_parallel_size). EP x ETP must equal
    # the 8 ranks of a stage. With ETP>1 every rank owns a 1/ETP slice of the ffn dimension of
    # ALL experts instead of 1/EP of the experts, so tokens never leave the rank: the per-layer
    # AllGather + ReduceScatter of the hidden states (268 MB per rank per layer at EP4) becomes
    # one all-reduce of the fc2 output (50 MB) -- a different ownership structure, see
    # source/bound_etp.py. EP is then 8/ETP.
    if [[ -n "${ETP:-}" ]]; then
        sed -i "s/^  --expert_tensor_parallel_size 1 \\\\$/  --expert_tensor_parallel_size ${ETP} \\\\/" "$dir/project/scripts/run_train_megatron.sh"
        grep -q -- "--expert_tensor_parallel_size ${ETP}" "$dir/project/scripts/run_train_megatron.sh" || { echo "ETP insert did not apply" >&2; exit 2; }
    fi
    # OVERLAP_MOE=1: --overlap_moe_expert_parallel_comm (Megatron combined_1f1b schedule). Hides
    # the MoE dispatch/combine communication behind the other micro-batch's compute. Only the
    # alltoall dispatcher implements the fine-grained callables it needs, so use with
    # DISPATCHER=alltoall. TP=1/CP=1 here, so the CUDA_DEVICE_MAX_CONNECTIONS warning does not apply.
    if [[ "${OVERLAP_MOE:-0}" == 1 ]]; then
        # swift rejects unknown CLI flags (r223: remaining_argv), so pass it through
        # --megatron_extra_kwargs, which the A2A dispatcher branch of the base script already sets.
        python3 - "$dir/project/scripts/run_train_megatron.sh" <<'PY'
import json, re, sys
path = sys.argv[1]
text = open(path).read()
if "overlap_moe_expert_parallel_comm" not in text:
    # the alltoall branch has no megatron_extra_kwargs line yet; add one right after dispatcher type
    text, n = re.subn(r'^(DISPATCHER_ARGS=\(--moe_token_dispatcher_type "\$\{SFT_QWEN_DISPATCHER:-alltoall\}"\))$',
                      r"\1\n  DISPATCHER_ARGS+=(--megatron_extra_kwargs '{\"variable_seq_lengths\":false,\"overlap_moe_expert_parallel_comm\":true}')",
                      text, count=1, flags=re.M)
    assert n == 1, "dispatcher line not found"
    open(path, "w").write(text)
PY
        grep -q "overlap_moe_expert_parallel_comm" "$dir/project/scripts/run_train_megatron.sh" || { echo "OVERLAP_MOE insert did not apply" >&2; exit 2; }
    fi
    # COUNTS_DUMP=1: per-call per-expert counts to /tmp/counts.rank<R>.jsonl (rank 0 only).
    if [[ "${COUNTS_DUMP:-0}" == 1 ]]; then
        # the export value is expanded by run_train_megatron.sh itself ($root is not defined there
        # the same way), so pass the literal path via the launcher variable in a python rewrite
        python3 - "$dir/project/scripts/run_train_megatron.sh" "/repro/trials/$TRIAL" <<'PY'
import sys
path, dump_dir = sys.argv[1], sys.argv[2]
text = open(path).read()
if "QWEN_COUNTS_DUMP" not in text:
    text = text.replace("export PYTHONUNBUFFERED=1",
                        "export PYTHONUNBUFFERED=1\nexport QWEN_COUNTS_DUMP=1\nexport QWEN_COUNTS_DUMP_PATH=" + dump_dir, 1)
    open(path, "w").write(text)
PY
        grep -q "QWEN_COUNTS_DUMP=1" "$dir/project/scripts/run_train_megatron.sh" || { echo "COUNTS_DUMP env did not apply" >&2; exit 2; }
    fi
    # PERMUTE_FUSION=0 turns off TE's fused MoE permute (crashes on this TE/MUSA build with the alltoall dispatcher).
    if [[ "${PERMUTE_FUSION:-1}" == 0 ]]; then
        sed -i 's/--moe_permute_fusion true/--moe_permute_fusion false/' "$train"
    fi
    # TCP_IFNAME: interface for the pipeline TCP mesh (default: whatever reaches MASTER_ADDR, i.e. bond0);
    # the 400 GbE ports (172.21.4.x, ens13np0) do 4 GB/s vs 2.6 on bond0 but are only same-subnet among 32.16/.17/.20.
    find "$dir/project" -type f -print0 | sort -z | xargs -0 sha256sum > "$dir/source.sha256"
    printf 'model=qwen\nvariant=%s\nhost=%s\nimage=%s\nsteps=%s\nprofile=%s\nport=%s\nnnodes=%s\npp=%s\nep=%s\nmb_per_rank=%s\nglobal_batch=%s\nrecomp=%s\nmoe_window=%s\nlayout=%s\nrouter_dtype=%s\nskip_rank1=%s\ngloo_p2p=%s\nrdma=%s\nace=%s\ntcp_ifname=%s\ndispatcher=%s\nstaged_at=%s\n' \
        "$VARIANT" "$(hostname -s)" "$image" "$STEPS" "$PROFILE" "$PORT" "$NNODE" "$NNODE" "$EP" "$MB_PER_RANK" "$(( MB_PER_RANK * 8 ))" \
        "$RECOMP" "$MOE_WINDOW" "$LAYOUT" "$ROUTER_DTYPE" "$SKIP_RANK1" "$GLOO_P2P" "$SFT_RDMA" "${ACE:-0}" "$TCP_IFNAME" "${DISPATCHER:-allgather}" "$(date -Is)" > "$dir/trial.env"
    printf '%s\n' "$MASTER_ADDR" > "$dir/master.addr"
else
    # Wait for node 0 to finish staging (source.sha256 is written last).
    for _ in $(seq 1 180); do
        [[ -f "$root/trials/$TRIAL/source.sha256" && -f "$root/trials/$TRIAL/master.addr" ]] && break
        sleep 1
    done
    test -f "$root/trials/$TRIAL/source.sha256"
    MASTER_ADDR="$(cat "$root/trials/$TRIAL/master.addr")"
    cd "$root"
fi
if command -v mthreads-gmi >/dev/null 2>&1; then
mthreads-gmi > "trials/$TRIAL/before_launch.node$NODE_RANK.gmi"
if awk '/Processes:/{p=1} p&&$1~/^[0-7]$/&&$2~/^[0-9]+$/{print; b=1} END{exit !b}' "trials/$TRIAL/before_launch.node$NODE_RANK.gmi"; then
    printf 'GPU processes are present on %s. Staged only.\n' "$(hostname -s)" >&2
    exit 4
fi
fi
env_args=( SFT_QWEN_DISPATCHER="${DISPATCHER:-allgather}" )
# MCCL_ACE=1 adds MCCL_ACE_COLL_BACKEND=1 only when set, so the default run never exports it
# (an empty value would reach MCCL and be parsed).
if [[ -n "${MCCL_ACE:-}" ]]; then env_args+=(MCCL_ACE_COLL_BACKEND="$MCCL_ACE"); fi
env_args+=( EXP_AVG_DTYPE=bf16 EXP_AVG_SQ_DTYPE=bf16 TRIAL_STEPS="$STEPS" S5000_PROFILE="$PROFILE" \
    NNODES="$NNODE" PP="$NNODE" MB_PER_RANK="$MB_PER_RANK" S5000_EP="$EP" SFT_RDMA="$SFT_RDMA" \
    QWEN_SKIP_RANK1_SYNC="$SKIP_RANK1" QWEN_GLOO_DEBUG="$QWEN_GLOO_DEBUG" QWEN_MEMPROFILE="$QWEN_MEMPROFILE" \
    QWEN_MOE_RECOMPUTE_WINDOW="$MOE_WINDOW" QWEN_MICROBATCHES_PER_STEP="$MB_PER_RANK" TRIAL="$TRIAL" QWEN_TCP_IFNAME="$TCP_IFNAME" QWEN_NO_COREATTN_RECOMP="${NO_COREATTN_RECOMP:-0}" QWEN_NO_COREATTN_STAGE="${NO_COREATTN_STAGE:-}" QWEN_CPU_PIN="${CPU_PIN:-0}" QWEN_BUCKET_ALL_STAGES="${BUCKET_ALL_STAGES:-0}" QWEN_TCP_ASYNC="${TCP_ASYNC:-0}" QWEN_TORCH_COMPILE="${TORCH_COMPILE:-0}" QWEN_COMPILE_STAGE="${COMPILE_STAGE:-1}" QWEN_COMPILE_MODE="${COMPILE_MODE:-default}" QWEN_COMPILE_REPORT="${COMPILE_REPORT:-64}" QWEN_COMPILE_AUDIO="${COMPILE_AUDIO:-0}" )
if [[ "${IN_CONTAINER:-0}" == 1 ]]; then
    # Inside the packaged image: the docker -e allowlist of start_sft_node.sh is replaced by the
    # env run_node.sh passed; the container cap (2400 s) becomes the caller's responsibility.
    exec env "${env_args[@]}" NPROC_PER_NODE=8 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="$PORT" \
        MCCL_SOCKET_IFNAME="${MCCL_SOCKET_IFNAME:-bond0}" NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}" \
        bash "trials/$TRIAL/container_sft.sh" qwen "$TRIAL"
fi
setsid nohup env "${env_args[@]}" \
    bash "trials/$TRIAL/start_sft_node.sh" qwen "$TRIAL" "$NODE_RANK" 0,1,2,3,4,5,6,7 "$image" "$MASTER_ADDR" "$PORT" \
    > "trials/$TRIAL/node$NODE_RANK.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "trials/$TRIAL/node$NODE_RANK.pid"
sleep 3
printf 'started %s node %s on %s PID %s master %s:%s\n' "$TRIAL" "$NODE_RANK" "$(hostname -s)" "$!" "$MASTER_ADDR" "$PORT"
