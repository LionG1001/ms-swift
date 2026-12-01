"""Move Swift's detached SFT logging reduction after the optimizer update."""


def enable_deferred_loss_reporting(trainer):
    import torch
    from swift.megatron.trainers.trainer import MegatronTrainer

    if not isinstance(trainer, MegatronTrainer) or trainer.args.task_type != "causal_lm":
        raise ValueError("Deferred reporting requires the Swift causal LM trainer.")
    if trainer.args.enable_channel_loss:
        raise ValueError("Deferred reporting requires channel loss metrics to be disabled.")
    original_loss = trainer.loss_func

    def loss_func(output_tensor, *, labels, loss_scale=None, channels=None, packed_seq_params=None):
        if not trainer.wrapped_models[0].training:
            return original_loss(
                output_tensor, labels=labels, loss_scale=loss_scale,
                channels=channels, packed_seq_params=packed_seq_params,
            )

        losses = output_tensor.float()
        loss_mask = labels != -100
        if trainer.args.enable_dft_loss:
            losses = losses * torch.exp(-losses.detach())
        if loss_scale is not None:
            losses = losses * loss_scale
        loss = torch.cat([torch.sum(losses * loss_mask).view(1), loss_mask.sum().view(1)])
        return loss[0].clone(), loss[1].detach().clone().to(torch.int), {"loss": loss.detach().clone()}

    trainer.loss_func = loss_func


def reduce_reported_loss(metrics):
    import torch
    from megatron.core import parallel_state as mpu

    reporting_loss = torch.stack([row["loss"] for row in metrics])
    torch.distributed.all_reduce(reporting_loss, group=mpu.get_data_parallel_group(with_context_parallel=True))
    for row, summed in zip(metrics, reporting_loss, strict=True):
        row["loss"] = summed
