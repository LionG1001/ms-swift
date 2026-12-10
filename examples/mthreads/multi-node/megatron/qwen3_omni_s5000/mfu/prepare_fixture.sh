#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help || ${1:-} == -h || $# -gt 1 ]]; then
    echo 'Usage: bash prepare_fixture.sh [SOURCE.wav]'
    [[ $# -le 1 ]]
    exit
fi

package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$package/configs/hosts.sh"
for path in "$MODEL_DIR" "$DATA_DIR" "${AUDIO_DEPS_DIR:-$WORK}"; do
    [[ $path == /* && $path != *:* ]] || { echo "Expected an absolute mount path: $path" >&2; exit 2; }
done
[[ -s $MODEL_DIR/model.safetensors.index.json ]] || { echo "Model index missing in $MODEL_DIR" >&2; exit 2; }
[[ ! -e $DATA_DIR && ! -L $DATA_DIR ]] || { echo "Fixture path exists: $DATA_DIR" >&2; exit 2; }

mounts=(-v "$package/tools:/opt/fixture:ro" -v "$MODEL_DIR:/model:ro")
args=()
if [[ $# == 1 ]]; then
    wav=$(realpath -- "$1")
    [[ -s $wav && -f $wav && $wav != *:* ]] || { echo "Invalid audio input: $1" >&2; exit 2; }
    mounts+=(-v "$wav:/input.wav:ro")
    args+=(--source /input.wav)
fi
if [[ -n $AUDIO_DEPS_DIR ]]; then
    [[ -d $AUDIO_DEPS_DIR ]]
    mounts+=(-v "$AUDIO_DEPS_DIR:/audio-deps:ro")
fi

parent=$(dirname -- "$DATA_DIR")
mkdir -p -- "$parent"
stage=$(mktemp -d "$parent/.omni-fixture-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
docker run --rm --pull=never --network=none --runtime=mthreads \
    -e MTHREADS_VISIBLE_DEVICES=none -e MUSA_VISIBLE_DEVICES= \
    -e PYTHONPATH=/audio-deps -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    "${mounts[@]}" -v "$stage:/fixture-output" --entrypoint python "$IMAGE" \
    /opt/fixture/prepare_fixture.py --model /model --output /fixture-output "${args[@]}"
mv -T --no-clobber -- "$stage" "$DATA_DIR"
[[ ! -d $stage ]] || { echo "Fixture path was created by another process: $DATA_DIR" >&2; exit 2; }
trap - EXIT
printf 'Fixture ready: %s\n' "$DATA_DIR"
