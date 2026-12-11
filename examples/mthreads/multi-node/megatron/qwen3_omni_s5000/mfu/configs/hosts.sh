# Shared paths and host-side defaults for the S5000 PP2 example.
# Edit the rail order for each host if its physical GPU/HCA layout differs.
# Inside a prepared Kubernetes training Pod the staged example is the default workspace.
if [[ -n ${KUBERNETES_SERVICE_HOST:-} ]]; then : "${LAUNCH_BACKEND:=pod}"; fi
LAUNCH_BACKEND=${LAUNCH_BACKEND:-docker}
case "$LAUNCH_BACKEND" in
    pod) : "${WORK:=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}" ;;
    docker) : "${WORK:=/mnt/shared/qwen-omni}" ;;
    *) printf 'Unknown LAUNCH_BACKEND: %s\n' "$LAUNCH_BACKEND" >&2; exit 2 ;;
esac
POD_SSH_PORT=${POD_SSH_PORT:-22}
MODEL_DIR=${MODEL_DIR:-"$WORK/models/Qwen3-Omni-30B-A3B-Instruct"}
DATA_DIR=${DATA_DIR:-"$WORK/fixtures/qwen"}
AUDIO_DEPS_DIR=${AUDIO_DEPS_DIR:-}
IMAGE=${IMAGE:-registry.mthreads.com/mcconline/training-suite@sha256:b91601ac87255e93bd97f2f7593c91fa65fcf8a7cd360cbe70028a2cb3694a45}
PORT=${PORT:-29870}
RUN_TIMEOUT_SECONDS=${RUN_TIMEOUT_SECONDS:-11200}
SSH_USER=${SSH_USER:-}
REMOTE_PACKAGE_DIR=${REMOTE_PACKAGE_DIR:-}
CONTROL_DIR=${CONTROL_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/qwen-omni/launches}

verified_rails=mlx5_2@ens3np0,mlx5_3@ens4np0,mlx5_4@ens1np0,mlx5_5@ens2np0,mlx5_6@ens7np0,mlx5_9@ens8np0,mlx5_10@ens5np0,mlx5_11@ens6np0
rails=("${QWEN_ROCE_RAILS_NODE0:-$verified_rails}" "${QWEN_ROCE_RAILS_NODE1:-$verified_rails}")
unset verified_rails
