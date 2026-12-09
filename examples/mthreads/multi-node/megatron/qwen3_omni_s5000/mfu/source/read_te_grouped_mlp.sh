#!/bin/bash
# How TE's GroupedLinear stores the per-expert weights in this image (read inside the image).
TE=$(python3 -c "import transformer_engine.pytorch.layer.grouped_linear as g; print(g.__file__)" 2>/dev/null | tail -n 1)
echo "grouped_linear.py: $TE"
grep -n -e "self.weight1" -e "self.weight2" -e "single_grouped_weight" -e "ParameterList" "$TE" | head -n 24 | cut -c1-170
M=/home/Megatron-LM/megatron/core/extensions/transformer_engine.py
echo "== Megatron's wrapper passes single_grouped_weight?"
grep -n -e "single_grouped_weight" -e "moe_single_grouped_weight" -e "def TEGroupedLinear" $M | head -n 12 | cut -c1-170
grep -n -e "moe_single_grouped_weight" -e "moe_use_grouped_tensor" /home/Megatron-LM/megatron/core/transformer/transformer_config.py | head -n 6 | cut -c1-170
echo "== what the run used"
grep -a -o -e "moe_single_grouped_weight=[A-Za-z]*" -e "moe_use_grouped_tensor=[A-Za-z]*" /repro/trials/r255_pp2_deepgemm/project/logs/*/train.node0.log | sort -u
