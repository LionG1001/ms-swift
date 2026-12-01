"""Reuse Megatron's deferred bucket gather for two BF16 distributed optimizers."""


def enable_single_param_gather(trainer):
    import torch
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    optimizer = trainer.optimizer
    if not isinstance(optimizer, ChainedOptimizer) or len(optimizer.chained_optimizers) != 2:
        raise ValueError("The benchmark expects two chained distributed optimizers.")
    first, second = optimizer.chained_optimizers
    if not all(isinstance(child, DistributedOptimizer) for child in (first, second)):
        raise ValueError("Dense and expert parameter updates must both use DistributedOptimizer.")
    if (
        not first.model_chunks
        or [id(chunk) for chunk in first.model_chunks] != [id(chunk) for chunk in second.model_chunks]
        or any(
            child.ddp_config.use_megatron_fsdp
            or child.ddp_config.overlap_param_gather
            or child.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
            for child in (first, second)
        )
        or optimizer.config.overlap_param_gather_with_optimizer_step
        or optimizer.config.reuse_grad_buf_for_mxfp8_param_ag
        or not trainer.config.bf16
        or trainer.config.fp8
        or trainer.config.fp4
    ):
        raise ValueError("Expected shared BF16 DDP chunks with non-overlapped parameter gathers.")

    # The native routine updates both shards before gathering each shared bucket once.
    optimizer.step_with_ready_grads = torch.no_grad()(optimizer._step_with_deferred_mxfp8_param_sync)
