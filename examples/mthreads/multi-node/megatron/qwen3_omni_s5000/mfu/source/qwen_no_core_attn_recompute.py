"""Disable Megatron's selective core-attention recompute (swift's default 'selective')
on selected pipeline stages only (QWEN_NO_COREATTN_RECOMP=1, QWEN_NO_COREATTN_STAGE).

With recompute_granularity=selective Megatron re-runs the flash-attention forward
inside backward (CheckpointWithoutOutput around core_attention): +1.6 ms per layer
per micro-batch for ~100 MiB/layer of saved attention tensors. In the PP2 layout
that trade is good on the bottleneck stage (the last one, time-bound) and bad on
the first stage (memory-bound at ~69 GiB with two in-flight micro-batches and idle
a third of the time): QWEN_NO_COREATTN_STAGE=1 disables the recompute on stage 1
only, leaving stage 0 with the memory (enough for 19/29 instead of 18/30)."""


import os

from megatron.core.transformer import transformer_block as _tb


def install():
    if os.environ.get("QWEN_NO_COREATTN_RECOMP", "0") != "1":
        return
    stages_env = os.environ.get("QWEN_NO_COREATTN_STAGE", "")
    rank = int(os.environ.get("RANK", "0"))
    ranks_per_node = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("NPROC_PER_NODE", "8")))
    stage = rank // max(ranks_per_node, 1)
    if stages_env.strip() and stage not in {int(s) for s in stages_env.split(",") if s.strip()}:
        return
    original = _tb.TransformerBlock.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.checkpoint_core_attention = False

    _tb.TransformerBlock.__init__ = init
    if rank == 0 or (stage == 1 and rank == ranks_per_node):
        print(f"QWEN_NO_COREATTN_RECOMP active on stage {stage} (rank {rank}): core attention forward is not recomputed in backward", flush=True)
