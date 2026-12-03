#!/usr/bin/env bash
# Two machines, 8 GPUs each. Expert parallel stays inside one machine.
# The second machine splits the fp32 Adam moments of those experts.
#
# JoyBuilder already injects PET_NNODES / PET_NODE_RANK / PET_NPROC_PER_NODE.
# The same command on every node:
#   bash scripts/run_train_megatron_2node.sh
#
# Manual launch, only NODE_RANK changes:
#   NODE_RANK=0 MASTER_ADDR=<node0 ip> bash scripts/run_train_megatron_2node.sh
#   NODE_RANK=1 MASTER_ADDR=<node0 ip> bash scripts/run_train_megatron_2node.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

pick() {
  local name value
  for name in "$@"; do
    value="${!name-}"
    if [[ -n "$value" ]]; then
      printf '%s' "$value"
      return 0
    fi
  done
  return 1
}

count_gpus() {
  local listed="" n=0
  if [[ -n "${MUSA_VISIBLE_DEVICES:-}" && "${MUSA_VISIBLE_DEVICES}" != "all" ]]; then
    listed="$MUSA_VISIBLE_DEVICES"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "all" ]]; then
    listed="$CUDA_VISIBLE_DEVICES"
  elif [[ -n "${CHOGORI_DEVICE_INDEX:-}" ]]; then
    listed="$CHOGORI_DEVICE_INDEX"
  fi
  if [[ -n "$listed" ]]; then
    awk -F, '{print NF}' <<<"$listed"
    return
  fi
  if command -v mthreads-gmi >/dev/null 2>&1; then
    n="$(mthreads-gmi -L 2>/dev/null | grep -c '^GPU ' || true)"
  fi
  if [[ "${n:-0}" -gt 0 ]]; then
    printf '%s' "$n"
    return
  fi
  printf '8'
}

usage() {
  cat >&2 <<'EOF'
This node has no rank or master address.

JoyBuilder sets these on every machine. Rank and the node IP differ; the rest match:
  PET_NNODES=2
  PET_NODE_RANK=0          # worker is 1; RANK is the same number
  PET_NPROC_PER_NODE=auto  # resolved to the visible GPU count, must be 8
  PET_MASTER_ADDR          # same on both; if absent, job-*-master-0 is used
  PET_MASTER_PORT          # same on both; default 29583

Same command on master and worker:
  bash scripts/run_train_megatron_2node.sh

Or set the job start command to that line. Do not start only the master.
EOF
}

HOST="$(hostname -s 2>/dev/null || hostname)"
JOB_BASE=""
if [[ "$HOST" =~ ^(job-.+)-(master|worker)-[0-9]+$ ]]; then
  JOB_BASE="${BASH_REMATCH[1]}"
fi

NODE_RANK="$(pick NODE_RANK PET_NODE_RANK RANK MLP_ROLE_INDEX SLURM_NODEID || true)"
MASTER_ADDR="$(pick MASTER_ADDR PET_MASTER_ADDR MLP_WORKER_0_HOST || true)"
if [[ -z "$MASTER_ADDR" && -n "$JOB_BASE" ]]; then
  MASTER_ADDR="${JOB_BASE}-master-0"
fi
MASTER_PORT="$(pick MASTER_PORT PET_MASTER_PORT MLP_WORKER_0_PORT || true)"
NNODES="$(pick NNODES PET_NNODES || true)"
NPROC_PER_NODE="$(pick NPROC_PER_NODE PET_NPROC_PER_NODE MLP_WORKER_GPU || true)"
if [[ -z "$NPROC_PER_NODE" || "$NPROC_PER_NODE" == "auto" ]]; then
  NPROC_PER_NODE="$(count_gpus)"
fi

export NODE_RANK
export MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-29583}"
export NPROC_PER_NODE
export NNODES="${NNODES:-2}"
export EXP_AVG_DTYPE=fp32
export EXP_AVG_SQ_DTYPE=fp32

if [[ -z "$NODE_RANK" || -z "$MASTER_ADDR" ]]; then
  usage
  exit 1
fi
if [[ ! "$NPROC_PER_NODE" =~ ^[0-9]+$ || "$NPROC_PER_NODE" -lt 1 ]]; then
  echo "NPROC_PER_NODE must be a GPU count, got ${NPROC_PER_NODE}" >&2
  exit 1
fi
if [[ "$NPROC_PER_NODE" -ne 8 ]]; then
  echo "This recipe keeps expert parallel inside one machine, so each node needs 8 GPUs. Got ${NPROC_PER_NODE}." >&2
  exit 1
fi

# Logs and results are results/${RUN_ID}-... and logs/${RUN_ID}-...
# A job name alone would reuse one directory and overwrite the previous run.
# Node 0 publishes one stamp; the other node reads it so both paths match.
if [[ -z "${RUN_ID:-}" ]]; then
  RID_DIR="$ROOT/logs/.2node_rendezvous"
  mkdir -p "$RID_DIR"
  RID_FILE="$RID_DIR/${MASTER_ADDR//[^A-Za-z0-9]/_}_${MASTER_PORT}.id"
  if [[ "$NODE_RANK" == "0" ]]; then
    STAMP="$(date +%Y%m%d-%H%M%S)"
    if [[ -n "$JOB_BASE" ]]; then
      RUN_ID="${JOB_BASE}-${STAMP}"
    else
      RUN_ID="$STAMP"
    fi
    printf '%s\n' "$RUN_ID" > "${RID_FILE}.tmp"
    mv -f "${RID_FILE}.tmp" "$RID_FILE"
  else
    start_ts="$(date +%s)"
    seen_mtime=0
    if [[ -f "$RID_FILE" ]]; then
      seen_mtime="$(stat -c %Y "$RID_FILE")"
    fi
    if [[ -f "$RID_FILE" && "$seen_mtime" -ge $((start_ts - 30)) ]]; then
      RUN_ID="$(tr -d '[:space:]' < "$RID_FILE")"
    else
      for _ in $(seq 1 120); do
        if [[ -f "$RID_FILE" ]]; then
          mtime="$(stat -c %Y "$RID_FILE")"
          if [[ "$mtime" -gt "$seen_mtime" ]]; then
            RUN_ID="$(tr -d '[:space:]' < "$RID_FILE")"
            break
          fi
        fi
        sleep 1
      done
    fi
    if [[ -z "${RUN_ID:-}" ]]; then
      echo "Timed out waiting for node 0 to publish RUN_ID at $RID_FILE." >&2
      echo "Start node 0 as well, or export the same RUN_ID on both machines." >&2
      exit 1
    fi
  fi
fi
export RUN_ID

echo "2-node: NNODES=$NNODES NODE_RANK=$NODE_RANK NPROC_PER_NODE=$NPROC_PER_NODE MASTER=${MASTER_ADDR}:${MASTER_PORT} RUN_ID=$RUN_ID host=$HOST"
exec bash "$ROOT/scripts/run_train_megatron.sh"
