"""Skip the unused MoE combine result while rebuilding a checkpoint's backward graph."""

from collections import Counter
from contextvars import ContextVar
from functools import wraps


def enable_replay_combine(trainer, emit, *, skip_routed_tail=False):
    import torch
    from mcore_bridge.model.modules.transformer_layer import TransformerLayer
    from megatron.core.tensor_parallel import activation_replay
    from megatron.core.transformer.moe import token_dispatcher
    from megatron.core.transformer.moe.fused_a2a import FusedCombine
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_layer import TransformerLayer as McoreTransformerLayer

    blocks = [module for model in trainer.unwrapped_models for module in model.modules()
              if isinstance(module, TransformerBlock)]
    if len(blocks) != 1:
        raise ValueError("Replay combine requires a single decoder block.")
    block, = blocks
    config = block.config
    if (
        (config.tensor_model_parallel_size, config.pipeline_model_parallel_size,
         config.context_parallel_size, config.expert_model_parallel_size) != (1, 1, 1, 8)
        or config.recompute_granularity != "full" or config.recompute_method != "uniform"
        or config.recompute_num_layers != 1 or config.distribute_saved_activations
        or not config.bf16 or config.fp8 or config.fp4 or config.hidden_dropout
        or config.moe_layer_recompute or config.overlap_moe_expert_parallel_comm
        or not config.moe_enable_deepep or config.cuda_graph_impl != "none"
        or config.fine_grained_activation_offloading or config.fused_residual_rmsnorm
        or config.enable_hyper_connections or config.sequence_parallel or config.mlp_padding_free
    ):
        raise ValueError("Replay combine requires eager BF16 layerwise checkpoints with ACE and zero dropout.")
    if len(block.layers) != 40:
        raise ValueError("Replay combine expects the 40-layer Qwen decoder.")
    for layer in block.layers:
        if type(layer) is not TransformerLayer or not layer.is_moe_layer or layer.hidden_dropout:
            raise ValueError(f"Unsupported replay combine layer {layer.layer_number}: {type(layer)!r}.")
        if layer._forward_post_mlp.__func__ is not McoreTransformerLayer._forward_post_mlp:
            raise ValueError("Replay combine expects the standard residual addition after the expert MLP.")
        dispatcher = layer.mlp.token_dispatcher
        if (type(dispatcher) is not token_dispatcher.MoEFlexTokenDispatcher
                or type(dispatcher._comm_manager) is not token_dispatcher._DeepepManager):
            raise ValueError(f"Unsupported replay combine token dispatcher: {type(dispatcher)!r}.")

    replay_rows = ContextVar("replay_combine_rows", default=None)
    routed_replay = ContextVar("routed_expert_replay", default=False)
    counts = Counter()
    transport = token_dispatcher.fused_combine

    class ReplayCombine(FusedCombine):
        @staticmethod
        def forward(ctx, x, group, handle, async_finish, allocate_on_comm_stream):
            ctx.group = group
            ctx.handle = handle
            ctx.async_finish = async_finish
            ctx.allocate_on_comm_stream = allocate_on_comm_stream
            # The checkpoint replay ends in a residual add. Autograd consumes its
            # gradient, and never reads the values of this fresh output.
            return x.new_zeros((replay_rows.get(), x.shape[-1])), None

    @wraps(transport)
    def fused_combine(x, group, handle, async_finish=False, allocate_on_comm_stream=False):
        if replay_rows.get() is None:
            return transport(x, group, handle, async_finish, allocate_on_comm_stream)
        if not x.requires_grad or x.dtype != torch.bfloat16 or x.ndim != 2 or handle is None:
            raise RuntimeError("Unexpected checkpoint combine input.")
        counts["skipped_calls"] += 1
        if counts["skipped_calls"] == 1:
            emit({"event": "replay_combine_first_skip", "tokens": replay_rows.get()})
        return ReplayCombine.apply(x, group, handle, async_finish, allocate_on_comm_stream)

    def wrap_combine(manager):
        combine = manager.combine

        @wraps(combine)
        def run(*args, **kwargs):
            if not activation_replay.is_replaying():
                return combine(*args, **kwargs)
            rows = manager.token_indices.shape[0]
            state = replay_rows.set(rows)
            try:
                return combine(*args, **kwargs)
            finally:
                replay_rows.reset(state)

        return run

    def record_fc2_skip():
        if not routed_replay.get():
            return False
        counts["skipped_fc2_forward"] += 1
        return True

    for layer in block.layers:
        manager = layer.mlp.token_dispatcher._comm_manager
        manager.combine = wrap_combine(manager)
        if skip_routed_tail:
            _enable_routed_tail(layer.mlp, manager, activation_replay, routed_replay, counts)
    token_dispatcher.fused_combine = fused_combine
    return counts, record_fc2_skip if skip_routed_tail else None


def _enable_routed_tail(experts, manager, activation_replay, routed_replay, counts):
    import torch
    from transformer_engine.pytorch import permutation

    routed = experts.routed_experts_compute
    restore = manager.get_restored_hidden_states_by_experts

    class ReplayUnpermute(permutation._moe_unpermute_mask_map):
        @staticmethod
        def forward(ctx, inp, row_id_map, merging_probs, restore_shape, pad_offsets, preallocated_act_f):
            if (
                not permutation.use_musa_kernel or inp.dtype != torch.bfloat16 or inp.ndim != 2
                or not inp.numel() or merging_probs is not None or pad_offsets is not None
                or row_id_map.ndim != 2 or row_id_map.shape != (32, restore_shape[0])
                or inp.shape[1] != restore_shape[1]
            ):
                raise RuntimeError("Unexpected replay unpermute layout.")
            ctx.save_for_backward(row_id_map, None)
            ctx.num_tokens, ctx.hidden_size = restore_shape
            ctx.num_experts, ctx.num_permuted_tokens = row_id_map.shape[0], inp.shape[0]
            ctx.with_probs = False
            return inp.new_empty(restore_shape)

    @wraps(routed)
    def routed_experts(*args, **kwargs):
        state = routed_replay.set(activation_replay.is_replaying())
        try:
            return routed(*args, **kwargs)
        finally:
            routed_replay.reset(state)

    @wraps(restore)
    def restore_hidden_states(hidden_states):
        if not activation_replay.is_replaying():
            return restore(hidden_states)
        counts["skipped_unpermute_forward"] += 1
        return ReplayUnpermute.apply(
            hidden_states, manager.reversed_mapping_for_combine, None,
            manager.hidden_shape_before_permute, None, None,
        )

    experts.routed_experts_compute = routed_experts
    manager.get_restored_hidden_states_by_experts = restore_hidden_states
