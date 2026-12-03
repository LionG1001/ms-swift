#!/usr/bin/env bash
# One-time: assemble $root/deps (the PYTHONPATH every trial container gets) from
# the off-cluster wheelhouse and the hash-verified helper scripts. PyPI is not
# reachable from these nodes, so the wheels were downloaded locally into
# wheels/; deps_src/ holds the four modules the 11/27 sft_main.py and callback
# import (flops_mbu, patch_megatron_logits, patch_moe_a2a_overlap, ace_alltoall).
# The image lacks librosa and qwen_omni_utils; audioread and pooch are librosa
# dependencies the image also lacks.
set -euo pipefail
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
image=dockerhub.kubekey.local/his-test/training-suite:v2.2.0
cd "$root"
mkdir -p deps
cp deps_src/*.py deps/
docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=0 -e MUSA_VISIBLE_DEVICES=0 \
    -v "$root:/repro" --workdir /repro --entrypoint bash "$image" -c '
set -euo pipefail
pip install --no-index --find-links /repro/wheels --target /repro/deps --no-deps -q \
    qwen-omni-utils==0.0.9 audioread==3.0.1 pooch==1.8.2 librosa==0.11.0
export PYTHONPATH=/repro/deps
python - <<"PY"
import importlib.metadata as m
import ace_alltoall, audioread, flops_mbu, librosa, patch_megatron_logits, patch_moe_a2a_overlap, pooch, qwen_omni_utils
print("qwen-omni-utils", m.version("qwen_omni_utils"), qwen_omni_utils.__file__)
print("librosa", m.version("librosa"), "audioread", m.version("audioread"), "pooch", m.version("pooch"))
print("deps import OK")
PY'
ls deps
