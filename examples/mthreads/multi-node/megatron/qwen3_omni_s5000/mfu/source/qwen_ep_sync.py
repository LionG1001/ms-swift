"""Align the EP group before each MoE dispatch (diagnostic for the collective wait).

The 2-node trace shows the node-internal EP collectives (8 MB AllGather) at p50 1.17 ms while the
same collective measured with the ranks synchronised takes 208 us, and the per-rank pair counts are
within 1.16x. So the collectives wait for the slowest rank to arrive. This patch puts a barrier on
the EP group right before the dispatch: the wait moves into the barrier and the collective that
follows should drop to its transport time. If the *step time* stays the same, the wait is
intrinsic to the ranks being desynchronised (and the fix is to make every rank's dispatch path take
the same time); if the step gets faster, the desynchronisation was itself costing time.

Enable with QWEN_EP_SYNC=1 (diagnostic, not an optimisation).
"""
import os

import torch


def install():
    if os.environ.get("QWEN_EP_SYNC", "0") != "1":
        return
    from megatron.core.transformer.moe import token_dispatcher
    from megatron.core import parallel_state

    dispatcher = token_dispatcher.MoEAllGatherTokenDispatcher
    original = dispatcher.dispatch_postprocess
    reported = []

    def dispatch_postprocess(self, hidden_states, probs):
        group = getattr(self, "tp_ep_group", None)
        if group is None:
            group = parallel_state.get_tensor_and_expert_parallel_group()
        if not reported and os.environ.get("RANK", "0") == "0":
            print("QWEN_EP_SYNC: EP-group barrier before each dispatch (diagnostic)", flush=True)
            reported.append(1)
        torch.distributed.barrier(group=group, device_ids=[torch.musa.current_device()])
        return original(self, hidden_states, probs)

    dispatcher.dispatch_postprocess = dispatch_postprocess
