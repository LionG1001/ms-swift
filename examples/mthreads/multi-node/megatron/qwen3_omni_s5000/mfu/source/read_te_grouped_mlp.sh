#!/bin/bash
# The two conventions a drop-in expert MLP must copy from TEGroupedMLP: the gated activation
# (which half of fc1's output is activated) and where permuted_probs is multiplied.
E=/home/Megatron-LM/megatron/core/transformer/moe/experts.py
echo "== activation / glu handling"
grep -n -e "def glu" -e "def _glu" -e "chunk(" -e "activation_func(" -e "glu(" -e "bias_geglu" -e "bias_swiglu" -e "swiglu" -e "activation_func_clamp" $E | sed -n "1,40p" | cut -c1-160
S=$(grep -n "    def forward" $E | awk -F: -v s=182 '$1>s{print $1; exit}')
echo "== TEGroupedMLP.forward from line $S"
sed -n "${S},$((S+75))p" $E | grep -v "^\s*#" | cut -c1-150
echo "== megatron.utils / tensor_parallel glu definition"
grep -rn -e "def glu" -e "x, gates = torch.chunk" -e "gates, x = torch.chunk" /home/Megatron-LM/megatron/core/transformer/mlp.py /home/Megatron-LM/megatron/core/fusions/fused_bias_swiglu.py 2>/dev/null | head -n 8 | cut -c1-170
echo "== our hook: dispatch_with_probs and what it returns"
sed -n "1,27p" /repro/source/qwen_opt_permute_reuse.py | cut -c1-170
