"""Windowed MoE recompute for pipeline stages that hold several in-flight micro-batches.

Megatron decides MoE recomputation once at init (moe_layer.py: `self.recompute_moe =
recompute_granularity == 'selective' and 'moe' in recompute_modules`) and applies it
to every micro-batch. In a pipeline, only the micro-batches that stay in flight the
longest (the warmup ones) drive the activation peak, so recomputing MoE on all of
them pays 0.5 s per micro-batch per stage for memory that is only needed by a
fraction of them. Following the Pipedream window rule (schedules.py: max_outstanding
_backprops = warmup + 1), this patch flips `layer.recompute_moe` per micro-batch:
micro-batch k uses MoE recompute iff (k % window) < N, window = pp_size - pp_rank;
stages with window == 1 (the last stage holds one micro-batch) never recompute.

Requires recompute_granularity=selective and "moe" in recompute_modules so the
checkpoint wrappers exist; QWEN_MOE_RECOMPUTE_WINDOW=N (0 disables) and
QWEN_MICROBATCHES_PER_STEP=m must be set.
"""

import os

import torch
from megatron.core import parallel_state
from megatron.core.transformer import transformer_block as _tb


def install():
    n = int(os.environ.get("QWEN_MOE_RECOMPUTE_WINDOW", "0"))
    if n <= 0:
        return
    m = int(os.environ.get("QWEN_MICROBATCHES_PER_STEP", "0"))
    # One pipeline stage per node: stage rank = RANK // ranks-per-node, window = pp - stage rank.
    # Resolved lazily because parallel_state is not initialised at install time.
    state = {"window": None}
    original = _tb.TransformerBlock.forward
    counter = [0]

    def forward(self, *args, **kwargs):
        if state["window"] is None:
            pp = int(os.environ.get("PP", "1"))
            ranks_per_node = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("NPROC_PER_NODE", "8")))
            rank = int(os.environ.get("RANK", "0")) // max(ranks_per_node, 1)
            state["window"] = pp - rank
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"QWEN_MOE_RECOMPUTE_WINDOW={n}: window={state['window']} (pp={pp}, stage={rank}), micro-batches/step={m}", flush=True)
        window = state["window"]
        if m > 0 and torch.is_grad_enabled():
            k = counter[0] % m
            counter[0] += 1
            # Stages with a single in-flight micro-batch (the last stage) never need the
            # memory relief: force recompute off there instead of leaving the init value
            # (which is True whenever "moe" is in recompute_modules).
            flag = window > 1 and (k % window) < n
            for layer in self.layers:
                if getattr(layer, "recompute_moe", None) is not None:
                    layer.recompute_moe = flag
        return original(self, *args, **kwargs)

    _tb.TransformerBlock.forward = forward
