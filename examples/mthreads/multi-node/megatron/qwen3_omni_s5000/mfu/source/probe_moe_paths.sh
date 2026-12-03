#!/usr/bin/env bash
# Inspect the Megatron MoE dispatch path and TE grouped GEMM for host synchronisations.
set -uo pipefail
IMG=${IMG:-dockerhub.kubekey.local/his-test/training-suite:v2.2.0}
docker run --rm --entrypoint bash "$IMG" -c '
python3 - <<"PY"
import importlib, os
for name in ("megatron.core.transformer.moe.token_dispatcher", "megatron.core.transformer.moe.moe_utils",
             "megatron.core.transformer.moe.experts", "transformer_engine.pytorch.module.grouped_linear"):
    try:
        m = importlib.import_module(name)
        print(name, "->", m.__file__)
    except Exception as e:
        print(name, "-> import failed:", e)
PY
' 2>&1 | grep -v -e "Error loading" -e "^WARNING"
