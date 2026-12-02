#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    printf 'Usage: bash prepare-inputs.sh SHARED_ROOT [MODEL_DIR]\n' >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=${1%/}
model_dir=${2:-"$root/models/Qwen3.6-35B-A3B"}
dataset_dir="$root/data/InsQABench.5feac38b"
dataset="$dataset_dir/commonsense_train.json"
model_checksums="$script_dir/../model-shards.sha256"
if [[ $root != /* || $model_dir != /* ]]; then
    printf 'Use absolute paths for the shared root and model directory.\n' >&2
    exit 2
fi

mkdir -p -- "$root/download" "$root/runs" "$dataset_dir"
model_ready=1
[[ -r "$model_dir/config.json" && -r "$model_dir/model.safetensors.index.json" ]] || model_ready=0
while read -r _ shard; do
    if [[ ! -r "$model_dir/$shard" ]]; then
        model_ready=0
        break
    fi
done < "$model_checksums"
if (( ! model_ready )); then
    hf download Qwen/Qwen3.6-35B-A3B \
        --revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7 --local-dir "$model_dir"
fi
(cd -- "$model_dir" && sha256sum -c "$model_checksums")
printf '0\n' > "$root/download/verify.exit"

if [[ ! -r $dataset ]]; then
    hf download JaneDing2025/InsQABench commonsense_train.json --repo-type dataset \
        --revision 5feac38b5e8fe2dec3a5deb5ffe7b7a26578018c --local-dir "$dataset_dir"
fi
printf '25e585d781fc625dfe1b17365613c846ad0506d2491e5c1e00d897c273b64ef2  %s\n' \
    "$dataset" | sha256sum -c
