"""Run the existing Megatron LM head and loss only at supervised SFT positions."""

import os
from collections import Counter
from functools import partial


def checkpointed_projection(project_and_loss, hidden, targets, rows_per_chunk, *, retain_ce_stats=False):
    import torch
    from torch.utils.checkpoint import checkpoint

    losses = [
        checkpoint(
            partial(project_and_loss, replay_stats=[]) if retain_ce_stats else project_and_loss,
            features, labels, use_reentrant=False, preserve_rng_state=False,
        )
        for features, labels in zip(hidden.split(rows_per_chunk), targets.split(rows_per_chunk), strict=True)
    ]
    return torch.cat(losses)


def supervised_positions_loss(
    *, hidden_states, output_layer, output_weight, labels, runtime_gather_output,
    compute_language_model_loss, counts=None, tiled_loss=None, rows_per_chunk=0, retain_ce_stats=False,
):
    import torch

    flat_labels = labels.transpose(0, 1).reshape(-1)
    positions = torch.nonzero(flat_labels != -100).flatten()
    if positions.numel() == 0:
        if counts is not None:
            counts["dense_empty"] += 1
        logits, _ = output_layer(
            input_=hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output,
        )
        return compute_language_model_loss(labels, logits)

    if counts is not None:
        counts["sparse"] += 1
        counts["projected_tokens"] += positions.numel()
        counts["input_positions"] += flat_labels.numel()
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(0, positions)
    targets = flat_labels.index_select(0, positions).unsqueeze(0)

    def project(features):
        logits, _ = output_layer(
            input_=features.unsqueeze(1), weight=output_weight, runtime_gather_output=runtime_gather_output,
        )
        return logits

    if rows_per_chunk and hidden.shape[0] > rows_per_chunk:
        def project_and_loss(features, targets, *, replay_stats=None):
            logits = project(features).squeeze(1)
            if replay_stats is None:
                return tiled_loss(logits, targets)
            if counts is not None:
                counts["ce_stats_reused" if replay_stats else "ce_stats_saved"] += 1
            return tiled_loss(logits, targets, replay_stats=replay_stats)

        loss = checkpointed_projection(
            project_and_loss, hidden, targets.flatten(), rows_per_chunk, retain_ce_stats=retain_ce_stats,
        )
        if counts is not None:
            counts["tiled_ce"] += 1
            counts["checkpointed_projection"] += 1
    else:
        logits = project(hidden)
        if (tiled_loss is not None and logits.dtype == torch.bfloat16
                and logits.device.type == "musa" and logits.is_contiguous()):
            loss = tiled_loss(logits.squeeze(1), targets.flatten())
            if counts is not None:
                counts["tiled_ce"] += 1
        else:
            loss = compute_language_model_loss(targets, logits).flatten()
    restored = loss.new_zeros(flat_labels.shape).index_copy(0, positions, loss)
    return restored.reshape(labels.shape[1], labels.shape[0]).transpose(0, 1).contiguous()


def enable_sparse_sft_head(trainer):
    from megatron.core.config_logger import has_config_logger_enabled

    if trainer.args.task_type != "causal_lm":
        raise ValueError("The supervised-only head requires causal LM labels.")
    tiled_loss = None
    rows_per_chunk = int(os.environ.get("QWEN36_HEAD_RECOMPUTE_ROWS", "0"))
    retain_ce_stats = os.environ.get("QWEN36_HEAD_RETAIN_CE_STATS") == "1"
    if os.environ.get("QWEN36_TILED_VOCAB_CE") == "1":
        from megatron_tiled_vocab_cross_entropy import tiled_vocab_cross_entropy

        tiled_loss = tiled_vocab_cross_entropy
    if rows_per_chunk < 0 or (rows_per_chunk and tiled_loss is None):
        raise ValueError("Chunked head recompute requires a positive row count and tiled cross-entropy.")
    counts = Counter()
    for model in trainer.unwrapped_models:
        gpt = model.language_model
        if not gpt.post_process:
            continue
        if (
            gpt.config.tensor_model_parallel_size != 1
            or gpt.config.context_parallel_size != 1
            or gpt.config.sequence_parallel
            or gpt.config.mtp_num_layers
            or gpt.config.use_mup
            or gpt.fuse_linear_cross_entropy
        ):
            raise ValueError("The supervised-only head expects an unsharded, standard LM projection.")
        previous = gpt._postprocess
        counts["modules"] += 1

        def postprocess(*args, previous=previous, gpt=gpt, **kwargs):
            labels = kwargs.get("labels")
            hidden = kwargs.get("hidden_states")
            if (
                args or not gpt.training or labels is None or labels.ndim != 2
                or hidden is None or hidden.ndim != 3 or hidden.shape[:2] != labels.T.shape
                or kwargs.get("inference_context") is not None or kwargs.get("inference_params") is not None
                or kwargs.get("output_processor") is not None or has_config_logger_enabled(gpt.config)
            ):
                counts["native"] += 1
                return previous(*args, **kwargs)

            output_weight = None
            if gpt.share_embeddings_and_output_weights:
                output_weight = gpt.shared_embedding_or_output_weight()
            return supervised_positions_loss(
                hidden_states=hidden, output_layer=gpt.output_layer, output_weight=output_weight,
                labels=labels, runtime_gather_output=kwargs.get("runtime_gather_output"),
                compute_language_model_loss=gpt.compute_language_model_loss, counts=counts,
                tiled_loss=tiled_loss, rows_per_chunk=rows_per_chunk, retain_ce_stats=retain_ce_stats,
            )

        gpt._postprocess = postprocess
    return counts
