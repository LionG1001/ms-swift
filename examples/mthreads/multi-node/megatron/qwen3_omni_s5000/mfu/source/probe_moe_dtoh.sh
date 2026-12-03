#!/usr/bin/env bash
# Inspect the custom Megatron MoE D2H path and TE GroupedLinear m_splits handling.
set -uo pipefail
IMG=${IMG:-dockerhub.kubekey.local/his-test/training-suite:v2.2.0}
docker run --rm --entrypoint bash "$IMG" -c '
M=/home/Megatron-LM/megatron/core/transformer/moe
echo "===== token_dispatcher.py 300-340 (allgather dispatch_postprocess) ====="
sed -n "300,340p" $M/token_dispatcher.py
echo "===== token_dispatcher.py 900-960 (_maybe_dtoh_and_synchronize) ====="
sed -n "900,960p" $M/token_dispatcher.py
echo "===== moe_utils.py: dtoh / move_tensor_to_cpu ====="
grep -n "def maybe_move_tensor_to_cpu\|dtoh\|DTOH\|side_stream\|record_stream" $M/moe_utils.py | cut -c1-180 | head -30
echo "===== knobs mentioning dtoh / sync ====="
grep -rn "dtoh\|DTOH" $M/*.py /home/Megatron-LM/megatron/core/transformer/transformer_config.py 2>/dev/null | cut -c1-180 | head -30
' 2>&1 | grep -v -e "Error loading" -e "^WARNING"
