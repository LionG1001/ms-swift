#!/usr/bin/env bash
# Prepare the throughput fixture: deterministic synthetic audio -> manifest.json + train.jsonl.
# Real datasets: swap the WAV for your own and use the same prepare_qwen_data.py (docs/GUIDE.md section 4).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="${QWEN_ROOT:?set QWEN_ROOT to the shared root (same absolute path on both nodes)}"
model="${QWEN_MODEL_DIR:-$root/models/Qwen3-Omni-30B-A3B-Instruct}"
data="${QWEN_DATA_DIR:-$root/fixtures/qwen}"
rows="${FIXTURE_ROWS:-192}"
wav="${FIXTURE_WAV:-$root/fixtures_src/qwen_speech_source.wav}"

echo "root=$root"; echo "model=$model"; echo "data=$data"
test -s "$model/model.safetensors.index.json" || {
    echo "model missing: $model/model.safetensors.index.json" >&2
    echo "download Qwen/Qwen3-Omni-30B-A3B-Instruct into \$QWEN_MODEL_DIR first (docs/GUIDE.md section 3)" >&2
    exit 2
}
if [ ! -s "$wav" ]; then
    mkdir -p "$(dirname "$wav")"
    python3 "$here/source/make_synthetic_wav.py" "$wav" 560
fi
mkdir -p "$data"
python3 "$here/source/ensure_chat_template.py" "$model" 2>/dev/null || true
python3 "$here/source/prepare_qwen_data.py" --model "$model" --source "$wav" --output "$data" --rows "$rows"
test -s "$data/manifest.json" && echo "data: ok ($data/manifest.json)"
echo "ready. Next: source hosts.env && IMAGE=... bash run_node.sh   (node 1 first, then node 0)"
