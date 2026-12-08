#!/bin/bash
# What the training image offers for the remedies in Megatron's MoE README (run inside the image):
#   docker run --rm --entrypoint bash -v <nfs>:/repro <image> /repro/source/stack_capabilities.sh
M=/home/Megatron-LM
echo "== megatron version: $(grep -h -E 'MAJOR|MINOR|PATCH' $M/megatron/core/package_info.py 2>/dev/null | tr -s ' \n' ' ')"
A=$M/megatron/training/arguments.py
for k in cuda-graph-impl cuda-graph-modules cuda-graph-warmup-steps moe-permute-fusion moe-router-fusion manual-gc manual-gc-interval delay-wgrad-compute cross-entropy-loss-fusion overlap-moe-expert-parallel-comm moe-token-dispatcher-type use-distributed-optimizer moe-dtoh-point moe-dtoh-overlap; do
  echo "$k: $(grep -c -- "--$k" $A)"
done
echo "== dtoh / sync point mentions in arguments.py and token_dispatcher.py"
grep -n -i -e "dtoh" -e "sync_point" -e "sync-point" $A | head -n 8 | cut -c1-160
grep -n -i -e "cuda_dtoh_point" -e "cuda_sync_point" $M/megatron/core/transformer/moe/token_dispatcher.py | head -n 12 | cut -c1-160
echo "== mcore_bridge models"
python3 - <<'PY' 2>&1 | tail -n 4 | cut -c1-600
import os
try:
    import mcore_bridge
    p = os.path.dirname(mcore_bridge.__file__)
    print("bridge", getattr(mcore_bridge, "__version__", "?"), p)
    print("models:", sorted(os.listdir(p + "/models")))
    for root, dirs, files in os.walk(p):
        for f in files:
            if "omni" in f.lower():
                print("omni file:", os.path.join(root, f).replace(p, ""), os.path.getsize(os.path.join(root, f)))
except Exception as e:
    print("bridge import failed:", repr(e))
PY
echo "== torch_musa graph / host allocator surface"
python3 - <<'PY' 2>&1 | tail -n 3 | cut -c1-400
import torch, torch_musa
m = torch.musa
print("torch", torch.__version__, "torch_musa", torch_musa.__version__)
print("CUDAGraph", hasattr(m, "CUDAGraph"), "graph", hasattr(m, "graph"), "graph_pool_handle", hasattr(m, "graph_pool_handle"),
      "is_available", m.is_available(), "host_memory_hooks", [n for n in dir(torch.cuda.memory) if "host" in n.lower()][:4])
PY
echo "== musa flash attention / sdpa kernels available"
python3 - <<'PY' 2>&1 | tail -n 3 | cut -c1-400
import torch, torch_musa
try:
    import torch_musa.utils as u
    print("musa utils:", [n for n in dir(u) if "flash" in n.lower() or "attn" in n.lower()][:6])
except Exception as e:
    print("utils:", repr(e))
try:
    import musattn; print("musattn", getattr(musattn, "__version__", "?"))
except Exception as e:
    print("musattn:", repr(e)[:120])
try:
    import flash_attn_musa; print("flash_attn_musa", getattr(flash_attn_musa, "__version__", "?"))
except Exception as e:
    print("flash_attn_musa:", repr(e)[:120])
PY
pip list 2>/dev/null | grep -i -e flash -e attn -e titan -e transformer_engine -e "megatron" -e bridge -e triton -e musa | cut -c1-90
