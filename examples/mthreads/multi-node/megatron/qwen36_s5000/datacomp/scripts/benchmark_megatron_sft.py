#!/usr/bin/env python3
"""Run the pinned MUSA Megatron-SWIFT training entry point with per-rank metrics."""

import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path


def main() -> None:
    affinity = None
    if mapping := os.environ.get("QWEN36_GPU_NUMA_MAP"):
        from megatron_rank_numa import bind_rank

        affinity = bind_rank(mapping)
    launcher_rank = int(os.environ["RANK"])
    rank_order = os.environ.get("QWEN36_RANK_ORDER")
    if rank_order:
        logical_ranks = [int(value) for value in rank_order.split(",")]
        world_size = int(os.environ["WORLD_SIZE"])
        if sorted(logical_ranks) != list(range(world_size)) or not 0 <= launcher_rank < world_size:
            raise ValueError("QWEN36_RANK_ORDER must map each launcher rank to one logical rank.")
        os.environ["RANK"] = str(logical_ranks[launcher_rank])

    if os.environ.get("QWEN36_MUSA_STREAM_AUTOTUNE") == "1":
        from megatron_musa_stream_autotune import use_musa_stream_autotune

        use_musa_stream_autotune()
    import musa_patch  # noqa: F401  # Apply the installed device adapters before importing Swift.
    import torch
    from accelerate import init_empty_weights
    from megatron.core import parallel_state as mpu
    from swift.megatron import megatron_pretrain_main, megatron_sft_main
    from swift.megatron.arguments import MegatronSftArguments
    from swift.megatron.callbacks import MegatronCallback, megatron_callbacks_map
    from swift.megatron.trainers.base import BaseMegatronTrainer

    run = Path(os.environ["QWEN36_RUN_DIR"])
    rank = int(os.environ["RANK"])
    training_mode = os.environ.get("QWEN36_TRAINING_MODE", "sft")
    if training_mode not in ("sft", "pretrain"):
        raise ValueError("QWEN36_TRAINING_MODE must be sft or pretrain.")
    if training_mode == "pretrain" and os.environ.get("QWEN36_SPARSE_SFT_HEAD") == "1":
        raise ValueError("Pretraining requires the standard full-vocabulary loss.")
    train_main = megatron_pretrain_main if training_mode == "pretrain" else megatron_sft_main
    datacomp_caption = os.environ.get("QWEN36_DATACOMP_CAPTION") == "1"
    masked_caption_ce = os.environ.get("QWEN36_DATACOMP_MASKED_CE") == "1"
    sparse_caption_head = os.environ.get("QWEN36_DATACOMP_SPARSE_HEAD") == "1"
    trim_masked_gdn = os.environ.get("QWEN36_DATACOMP_TRIM_GDN") == "1"
    trim_masked_attention = os.environ.get("QWEN36_DATACOMP_TRIM_ATTENTION") == "1"
    cpu_optimizer_gather = os.environ.get("QWEN36_CPU_OPTIMIZER_GATHER") == "1"
    datacomp_mlp_rows = None
    if (masked_caption_ce or sparse_caption_head) and not datacomp_caption:
        raise ValueError("Caption loss optimizations require DataComp encoding.")
    if masked_caption_ce and sparse_caption_head:
        raise ValueError("Choose masked CE or sparse caption projection, not both.")
    if (trim_masked_gdn or trim_masked_attention) and not datacomp_caption:
        raise ValueError("Masked suffix trimming requires DataComp encoding.")
    if cpu_optimizer_gather and not datacomp_caption:
        raise ValueError("CPU optimizer metadata gather requires DataComp encoding.")
    original_prepare_batch = BaseMegatronTrainer._prepare_batch
    original_get_data_collator = BaseMegatronTrainer._get_data_collator
    save_checkpoints = os.getenv("QWEN36_SAVE_CHECKPOINTS") == "1"
    original_train_step = BaseMegatronTrainer.train_step
    original_model_processor = MegatronSftArguments.get_model_processor
    profile_step = int(os.environ.get("QWEN36_PROFILE_STEP", "0"))
    profile_ranks = {int(value) for value in os.environ.get("QWEN36_PROFILE_RANKS", "0,8").split(",")}
    profile_mode = os.environ.get("QWEN36_PROFILE_MODE", "kineto")
    if profile_mode not in ("kineto", "ace-events"):
        raise ValueError("QWEN36_PROFILE_MODE must be kineto or ace-events.")
    audit_step = int(os.environ.get("QWEN36_AUDIT_STEP", str(profile_step)))
    route_audit_step = int(os.environ.get("QWEN36_ROUTE_AUDIT_STEP", "0"))
    audit_expert_load = os.environ.get("QWEN36_AUDIT_EXPERT_LOAD") == "1"
    route_sample_step = int(os.environ.get("QWEN36_ROUTE_SAMPLE_STEP", "0"))
    route_sample_ranks = {int(value) for value in os.environ.get("QWEN36_ROUTE_SAMPLE_RANKS", "0").split(",")}
    route_samples = {}
    capture_routes = False
    dispatch_audit_step = int(os.environ.get("QWEN36_DISPATCH_AUDIT_STEP", "0"))
    fingerprint_first_batch = os.environ.get("QWEN36_FINGERPRINT_BATCH") == "1"
    fixed_padding = os.environ.get("QWEN36_PAD_TO_MAX_LENGTH") == "1"
    padding_multiple = int(os.environ.get("QWEN36_PAD_TO_MULTIPLE_OF", "0"))
    if padding_multiple < 0 or (fixed_padding and padding_multiple):
        raise ValueError("Choose one padding mode and use a positive padding multiple.")
    defer_loss_reporting = os.environ.get("QWEN36_DEFER_LOSS_REPORTING") == "1"
    attention_mode = os.environ.get("QWEN36_MUSA_SDPA")
    if trim_masked_attention and attention_mode != "1":
        raise ValueError("Masked attention suffix trimming requires MUSA SDPA.")
    grouped_kv = os.environ.get("QWEN36_TILELANG_GROUPED_KV") == "1"
    if grouped_kv and attention_mode != "tilelang":
        raise ValueError("QWEN36_TILELANG_GROUPED_KV=1 requires QWEN36_MUSA_SDPA=tilelang.")
    elide_causal_mask = attention_mode == "tilelang" or os.environ.get("QWEN36_ELIDE_CAUSAL_MASK") == "1"
    causal_mask = None
    causal_mask_counts = {"elided": 0, "retained": 0}

    with (run / f"megatron.rank{rank}.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        def emit(row):
            log.write(json.dumps(row, allow_nan=False) + "\n")

        emit({"event": "training_mode", "mode": training_mode})
        if affinity is not None:
            emit({"event": "gpu_local_cpu_affinity", **affinity})
        if os.environ.get("QWEN36_PACKED_EP_SCHEDULE") == "1":
            from megatron_packed_ep_schedule import enable_packed_ep_schedule

            enable_packed_ep_schedule(
                emit, fence_combine_payload=os.environ.get("QWEN36_PACKED_EP_COMBINE_EVENT") == "1",
                protect_combine_reuse=os.environ.get("QWEN36_PACKED_EP_REUSE_FENCE") == "1",
            )
        ace_capacity = int(os.environ.get("QWEN36_ACE_TOKEN_CAPACITY", "0"))
        if ace_capacity:
            if os.environ.get("USE_DEEPEP_ACE") != "1":
                raise ValueError("ACE token capacity requires USE_DEEPEP_ACE=1")
            from megatron_ace_capacity import set_ace_token_capacity

            emit({"event": "ace_uniform_capacity", **set_ace_token_capacity(ace_capacity)})
        fla_rmsnorm_counts = None
        if os.environ.get("QWEN36_FLA_RMSNORM") == "1":
            from megatron_fla_rmsnorm import enable_fla_rmsnorm

            if os.environ.get("QWEN36_TE_RMSNORM") == "1":
                raise ValueError("Select one fused RMSNorm backend.")
            fla_rmsnorm_counts = enable_fla_rmsnorm()
        te_rmsnorm_counts = None
        if os.environ.get("QWEN36_TE_RMSNORM") == "1":
            from megatron_te_rmsnorm import enable_te_rmsnorm

            te_rmsnorm_counts = enable_te_rmsnorm()
        restore_mtp_transport = None
        if datacomp_caption:
            from megatron_datacomp_caption import datacomp_trainable_parameters, install_datacomp_caption

            install_datacomp_caption()
            datacomp_get_data_collator = BaseMegatronTrainer._get_data_collator
            emit({"event": "datacomp_caption_collator", "min_pixels": 200704, "max_pixels": 200704})
            if "--mtp_num_layers" in sys.argv:
                from megatron_mtp_pipeline_transport import enable_mtp_pipeline_transport

                restore_mtp_transport = enable_mtp_pipeline_transport()
                emit({"event": "multimodal_mtp_pipeline_transport", "streams": 2})
        deferred_p2p_sends = None
        if os.environ.get("QWEN36_DEFER_P2P_SENDS") == "1":
            from megatron_p2p_deferred_send import enable_deferred_p2p_sends

            deferred_p2p_sends = enable_deferred_p2p_sends()

        if os.environ.get("QWEN36_NATIVE_EP_SCHEDULE_PLAN") == "1":
            from megatron_ep_overlap_plan import enable_qwen_text_ep_schedule_plan

            enable_qwen_text_ep_schedule_plan()
            emit({"event": "native_ep_schedule_adapter"})

        if rank_order:
            emit({
                "event": "rank_order",
                "launcher_rank": launcher_rank,
                "rank": rank,
                "local_rank": int(os.environ["LOCAL_RANK"]),
                "hostname": os.uname().nodename,
            })

        if os.environ.get("QWEN36_REQUIRE_FLA") == "1":
            from benchmark_fla import require_fla_gdn

            require_fla_gdn(emit)

        if os.environ.get("QWEN36_FLA_GATED_RMSNORM") == "1":
            from benchmark_fla import enable_fla_gated_rmsnorm

            enable_fla_gated_rmsnorm(emit)

        if os.environ.get("QWEN36_ROUTE_COMPACT") == "1":
            from megatron_route_compact import enable_route_compaction

            enable_route_compaction(emit)

        direct_wgrad = None
        restore_wgrad_overlap = None
        mate_wgrad_mode = os.environ.get("QWEN36_MATE_WGRAD")
        mate_layout_counts = None
        restore_mate_layout = None
        if mate_wgrad_mode in ("direct", "full"):
            from megatron_mate_wgrad import enable_mate_wgrad_layout

            mate_layout_counts, restore_mate_layout = enable_mate_wgrad_layout()
        if os.environ.get("QWEN36_MUSA_DIRECT_WGRAD_OVERLAP") == "1":
            from megatron_musa_grad_overlap import enable_musa_fused_wgrad_overlap

            direct_wgrad, restore_wgrad_overlap = enable_musa_fused_wgrad_overlap(emit)

        def sample_route(layer, indices):
            if capture_routes and layer not in route_samples:
                route_samples[layer] = indices.detach().to(dtype=torch.int16)

        configure_expert_placement = restore_expert_placement = None
        if placement_path := os.environ.get("QWEN36_EXPERT_PLACEMENT"):
            from megatron_expert_placement import install_expert_placement

            configure_expert_placement, restore_expert_placement = install_expert_placement(
                placement_path, emit, sample_route=sample_route if route_sample_step and rank in route_sample_ranks else None,
            )
        elif route_sample_step:
            raise ValueError("Logical route sampling requires QWEN36_EXPERT_PLACEMENT.")

        class StepMetrics(MegatronCallback):
            def on_train_begin(self):
                nonlocal datacomp_mlp_rows
                if self.args.context_parallel_size != 1:
                    raise ValueError("This token recorder requires CP1.")
                if os.environ.get("QWEN36_SHARED_EXPERT_OVERLAP") == "1":
                    from megatron.core.transformer.moe.moe_layer import MoELayer

                    routed = [
                        module for model in self.trainer.unwrapped_models for module in model.modules()
                        if isinstance(module, MoELayer)
                    ]
                    if len(routed) != 40 or any(
                        module.shared_experts is None or not module.config.moe_shared_expert_overlap
                        or module.token_dispatcher.shared_experts is not module.shared_experts
                        for module in routed
                    ):
                        raise RuntimeError("Shared experts were not attached to the Flex dispatcher.")
                    emit({"event": "shared_expert_overlap", "layers": len(routed)})
                self.te_wgrad_overlap_layers = ()
                if os.environ.get("QWEN36_TE_WGRAD_OVERLAP_AUDIT") == "1":
                    from megatron.core.transformer.moe.moe_layer import MoELayer

                    self.te_wgrad_overlap_layers = tuple(
                        module for model in self.trainer.unwrapped_models for module in model.modules()
                        if isinstance(module, MoELayer)
                    )
                    if not self.te_wgrad_overlap_layers or not all(
                        module.config.overlap_dispatch_backward_with_experts_wgrad
                        and module._delayed_wgrad_stream is not None
                        and module.experts.linear_fc1.delay_wgrad_compute
                        and module.experts.linear_fc2.delay_wgrad_compute
                        for module in self.te_wgrad_overlap_layers
                    ):
                        raise ValueError("Every routed MoE layer must use deferred TE wgrad on its MUSA stream.")
                    emit({"event": "te_wgrad_overlap_enabled", "modules": len(self.te_wgrad_overlap_layers)})
                self.expert_placement_counts = (
                    configure_expert_placement(self.trainer) if configure_expert_placement else None
                )
                tilelang_gdn = os.environ.get("QWEN36_TILELANG_GDN") == "1"
                tilelang_split_batch8 = os.environ.get("QWEN36_TILELANG_GDN_SPLIT_BATCH8") == "1"
                if tilelang_split_batch8 and (not tilelang_gdn or self.args.micro_batch_size != 8):
                    raise ValueError("Split TileLang GDN requires TileLang GDN and micro_batch_size=8.")
                stage_recompute = os.environ.get("QWEN36_STAGE_RECOMPUTE_LAYERS")
                retain_layers = os.environ.get("QWEN36_SAVE_ACTIVATION_LAYERS")
                gdn_only_layers = tuple(int(x) for x in os.environ.get("QWEN36_SAVE_GDN_LAYERS", "").split(",") if x)
                self.retained_activation_counts = None
                self.replay_combine_counts = None
                replay_fc2_skip = None
                if os.environ.get("QWEN36_SKIP_REPLAY_COMBINE") == "1":
                    from megatron_replay_combine import enable_replay_combine

                    self.replay_combine_counts, replay_fc2_skip = enable_replay_combine(
                        self.trainer, emit, skip_routed_tail=os.environ.get("QWEN36_SKIP_REPLAY_MOE_TAIL") == "1",
                    )
                if retain_layers or gdn_only_layers:
                    from megatron_retain_decoder_activations import retain_decoder_activations

                    layers = tuple(int(value) for value in retain_layers.split(",")) if retain_layers else ()
                    self.retained_activation_counts, self.restore_activation_checkpoints = (
                        retain_decoder_activations(self.trainer, layers, gdn_layers=gdn_only_layers)
                    )
                    if gdn_only_layers:
                        emit({"event": "selective_gdn_retention", "layers": gdn_only_layers})
                physical_stages = set(range(self.args.pipeline_model_parallel_size))
                full_gdn_stages = {
                    int(stage) for stage in os.environ.get("QWEN36_TILELANG_GDN_FULL_STAGES", "").split(",") if stage
                }
                gdn_prefix_layout = os.environ.get("QWEN36_TILELANG_GDN_PREFIX_LAYERS")
                gdn_prefix_layers = [int(value) for value in gdn_prefix_layout.split(",")] if gdn_prefix_layout else []
                if gdn_prefix_layers and (
                    not tilelang_gdn or not stage_recompute or len(gdn_prefix_layers) != len(physical_stages)
                    or min(gdn_prefix_layers) < 0
                ):
                    raise ValueError("Supply one nonnegative TileLang GDN prefix length per physical stage.")
                if full_gdn_stages and (
                    not tilelang_gdn or not full_gdn_stages <= physical_stages
                ):
                    raise ValueError("Full-stage TileLang GDN requires TileLang GDN and valid physical stage IDs.")
                if tilelang_gdn and (os.environ.get("QWEN36_FLA_GROUPED_GDN") != "1"
                                    or (not stage_recompute and full_gdn_stages != physical_stages)):
                    raise ValueError("TileLang GDN requires grouped GDN and either a stage replay layout or all stages.")
                tilelang_modules = set()
                if stage_recompute or tilelang_gdn:
                    from megatron.core.transformer.transformer_block import TransformerBlock

                    stage = mpu.get_pipeline_model_parallel_rank()
                    blocks = [block for model in self.trainer.unwrapped_models for block in model.modules()
                              if isinstance(block, TransformerBlock)]
                    chunk_count = self.args.virtual_pipeline_model_parallel_size or 1
                    if len(blocks) != chunk_count:
                        raise ValueError("Expected one text TransformerBlock per model chunk.")
                    if stage_recompute:
                        stage_layers = [int(value) for value in stage_recompute.split(",")]
                        if len(stage_layers) != len(physical_stages) or len(blocks) != 1:
                            raise ValueError("Supply one recompute count per physical stage with one model chunk.")
                        block, = blocks
                        layers = stage_layers[stage]
                        if (
                            block.config.recompute_granularity != "full" or block.config.recompute_method != "block"
                            or not 0 <= layers <= block.num_layers_per_pipeline_rank
                        ):
                            raise ValueError("Stage recompute requires a valid layer count and full block recompute.")
                        block.config.recompute_num_layers = layers
                        emit({
                            "event": "stage_recompute", "stage": stage, "layers": layers,
                            "decoder_layer_numbers": [layer.layer_number for layer in block.layers],
                        })
                    elif chunk_count > 1:
                        emit({
                            "event": "virtual_pipeline_chunks", "stage": stage,
                            "decoder_layer_numbers": [[layer.layer_number for layer in block.layers] for block in blocks],
                            "recompute_layers": [block.config.recompute_num_layers for block in blocks],
                            "overlap_p2p_comm": self.args.overlap_p2p_comm,
                            "overlap_moe_expert_parallel_comm": blocks[0].config.overlap_moe_expert_parallel_comm,
                        })
                    if tilelang_gdn:
                        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

                        for block in blocks:
                            if block.config.fp8 or block.config.fp4:
                                raise ValueError("TileLang GDN selection expects BF16.")
                            prefix = gdn_prefix_layers[stage] if gdn_prefix_layers else block.config.recompute_num_layers
                            if stage_recompute and prefix > len(block.layers):
                                raise ValueError("TileLang GDN prefix exceeds the decoder layers in this stage.")
                            tilelang_layers = block.layers if stage in full_gdn_stages else block.layers[:prefix]
                            for layer in tilelang_layers:
                                tilelang_modules.update(module for module in layer.modules()
                                                        if isinstance(module, Qwen3_5MoeGatedDeltaNet))
                        emit({"event": "tilelang_gdn_layers", "stage": stage, "module_count": len(tilelang_modules)})
                self.count_tokens = mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_last_stage(
                    ignore_virtual=True
                )
                if datacomp_caption:
                    emit({"event": "datacomp_parameter_placement", **datacomp_trainable_parameters(self.trainer)})
                self.moe_row_stats = None
                if datacomp_caption and self.args.mlp_padding_free:
                    from megatron.core.transformer.moe.moe_layer import MoELayer
                    from megatron_datacomp_mlp import DataCompMLPRows

                    datacomp_mlp_rows = DataCompMLPRows()
                    datacomp_mlp_rows.install(self.trainer)
                    emit({"event": "datacomp_compact_mlp", **datacomp_mlp_rows.counts})

                    layer = next((module for model in self.trainer.unwrapped_models for module in model.modules()
                                  if isinstance(module, MoELayer)), None)
                    if layer is None:
                        raise RuntimeError("No MoE layer found to verify the padding-free MLP path.")
                    available_rows = self.args.micro_batch_size * self.args.max_length
                    self.moe_row_stats = {"calls": 0, "compact_calls": 0, "total_rows": 0,
                                          "available_rows_per_call": available_rows, "max_rows": 0}

                    def observe_moe(_module, args, kwargs):
                        hidden = args[0] if args else kwargs["hidden_states"]
                        rows = hidden.shape[0] * hidden.shape[1]
                        self.moe_row_stats["calls"] += 1
                        self.moe_row_stats["compact_calls"] += int(rows < available_rows)
                        self.moe_row_stats["total_rows"] += rows
                        self.moe_row_stats["max_rows"] = max(self.moe_row_stats["max_rows"], rows)

                    layer.register_forward_pre_hook(observe_moe, with_kwargs=True)
                self.masked_caption_ce_counts = None
                self.sparse_caption_head_counts = None
                if masked_caption_ce:
                    from megatron_caption_ce import enable_masked_caption_ce

                    self.masked_caption_ce_counts = enable_masked_caption_ce(self.trainer)
                if sparse_caption_head:
                    from megatron_caption_head import enable_sparse_caption_head

                    self.sparse_caption_head_counts = enable_sparse_caption_head(self.trainer)
                self.masked_gdn_counts = None
                if trim_masked_gdn:
                    from megatron_masked_gdn import enable_masked_gdn

                    if datacomp_mlp_rows is None:
                        raise ValueError("GDN trimming requires the DataComp valid row registry.")
                    self.masked_gdn_counts = enable_masked_gdn(self.trainer, datacomp_mlp_rows.attention_prefix)
                self.sdpa_counts = None
                self.mate_wgrad_counts = None
                self.weighted_swiglu_counts = None
                self.fla_conv_counts = None
                self.fla_grouped_counts = None
                self.fla_kkt_counts = None
                self.deepep_counts = None
                self.deepep_ace_replay_counts = None
                if os.environ.get("QWEN36_ACE_REPLAY") == "1":
                    from megatron_ace_replay import enable_deepep_ace_replay

                    self.deepep_ace_replay_counts = enable_deepep_ace_replay(self.trainer)
                self.te_permutation_prefix_counts = None
                if os.environ.get("QWEN36_TE_PERMUTATION_PREFIX") == "1":
                    from megatron_te_permutation_prefix import enable_te_permutation_prefix

                    self.te_permutation_prefix_counts = enable_te_permutation_prefix(verify_first_call=True)
                self.sparse_head_counts = None
                self.checkpoint_routing_counts = None
                if os.environ.get("QWEN36_CHECKPOINT_ROUTING") == "1":
                    from megatron_checkpoint_routing import enable_checkpoint_routing

                    self.checkpoint_routing_counts = enable_checkpoint_routing(
                        self.trainer, verify=os.environ.get("QWEN36_CHECKPOINT_ROUTING_VERIFY") == "1"
                    )
                if os.environ.get("QWEN36_SINGLE_PARAM_GATHER") == "1":
                    from megatron_param_sync import enable_single_param_gather

                    enable_single_param_gather(self.trainer)
                    emit({"event": "single_param_gather", "enabled": True})
                if defer_loss_reporting:
                    from megatron_loss_reporting import enable_deferred_loss_reporting

                    enable_deferred_loss_reporting(self.trainer)
                    emit({
                        "event": "deferred_loss_reporting",
                        "enabled": True,
                        "reports_loss": mpu.is_pipeline_last_stage(ignore_virtual=True),
                    })
                if os.environ.get("QWEN36_SPARSE_SFT_HEAD") == "1":
                    from megatron_sparse_sft_head import enable_sparse_sft_head

                    self.sparse_head_counts = enable_sparse_sft_head(self.trainer)
                    emit({"event": "sparse_sft_head", "enabled": True})
                if attention_mode in ("1", "tilelang"):
                    from megatron_musa_sdpa import enable_musa_sdpa

                    if trim_masked_attention and datacomp_mlp_rows is None:
                        raise ValueError("Attention trimming requires the DataComp valid row registry.")
                    self.sdpa_counts = enable_musa_sdpa(
                        self.trainer, tilelang=attention_mode == "tilelang", grouped_kv=grouped_kv,
                        attention_prefix=datacomp_mlp_rows.attention_prefix if trim_masked_attention else None,
                        packed_backend=os.environ.get("QWEN36_PACKED_ATTENTION_BACKEND", "sdpa"),
                    )
                if mate_wgrad_mode in ("1", "direct", "full"):
                    from megatron_mate_wgrad import enable_mate_wgrad

                    self.mate_wgrad_counts = enable_mate_wgrad(
                        direct_only=mate_wgrad_mode in ("direct", "full"),
                        include_forward_and_dgrad=mate_wgrad_mode == "full",
                        replay_fc2_skip=replay_fc2_skip,
                        cache_splits=os.environ.get("QWEN36_MATE_CACHE_EXPERT_COUNTS") == "1",
                    )
                if os.environ.get("QWEN36_WEIGHTED_SWIGLU") == "1":
                    from megatron_weighted_swiglu import enable_weighted_swiglu

                    self.weighted_swiglu_counts = enable_weighted_swiglu(self.trainer)
                if os.environ.get("QWEN36_FLA_SHORT_CONV") == "1":
                    from benchmark_fla import enable_fla_short_convolution

                    self.fla_conv_counts = enable_fla_short_convolution()
                grouped_gdn = os.environ.get("QWEN36_FLA_GROUPED_GDN")
                if grouped_gdn in ("1", "fused_decay", "packed", "packed_fused_decay"):
                    from benchmark_fla import enable_fla_grouped_gdn

                    self.fla_grouped_counts = enable_fla_grouped_gdn(
                        fuse_decay=grouped_gdn.endswith("fused_decay"),
                        packed=grouped_gdn.startswith("packed"),
                        emit=emit,
                        tilelang_modules=tilelang_modules,
                        tilelang_split_batch8=tilelang_split_batch8,
                    )
                if grouped_gdn in ("probe_qk", "swift_packed"):
                    from benchmark_fla import diagnose_fla_packed_qk_grouping

                    self.fla_grouped_counts = diagnose_fla_packed_qk_grouping(
                        emit, require_swift_grouping=grouped_gdn == "swift_packed",
                    )
                packed_kkt = os.environ.get("QWEN36_FLA_PACKED_KKT") == "1"
                if packed_kkt or os.environ.get("QWEN36_FLA_SEPARATE_KKT") == "1":
                    from benchmark_fla import enable_fla_separate_kkt

                    self.fla_kkt_counts = enable_fla_separate_kkt(packed=packed_kkt)
                self.mate_gdn_prefill_counts = None
                if os.environ.get("QWEN36_MATE_GDN_PREFILL") == "1":
                    from megatron_fla_mate_prefill import enable_packed_mate_gdn_prefill

                    self.mate_gdn_prefill_counts, self.restore_mate_gdn_prefill = enable_packed_mate_gdn_prefill(
                        save_training_state=os.environ.get("QWEN36_MATE_GDN_SAVE_STATE") == "1",
                    )
                self.conv_adjoint_counts = None
                if os.environ.get("QWEN36_FLA_CONV_ADJOINT") == "1":
                    from megatron_fla_conv_adjoint import enable_packed_conv_adjoint

                    self.conv_adjoint_counts, self.restore_conv_adjoint = enable_packed_conv_adjoint()
                self.gdn_backward_counts = None
                if os.environ.get("QWEN36_FLA_GDN_BWD_TUNE") == "1":
                    from megatron_fla_gdn_backward import enable_packed_gdn_backward_tuning

                    self.gdn_backward_counts, self.restore_gdn_backward = enable_packed_gdn_backward_tuning()
                if rank == 0 and os.environ.get("QWEN36_CAPTURE_PACKED_GDN") == "1":
                    from probe_packed_kkt import capture_first_gdn

                    capture_first_gdn(self.trainer, run / "packed-gdn.rank0.pt")
                use_ace = os.environ.get("USE_DEEPEP_ACE") == "1"
                if use_ace or (self.args.packing and self.args.moe_enable_deepep):
                    from profile_megatron_step import record_deepep

                    self.deepep_counts = record_deepep(emit, ace=use_ace)
                    self.deepep_event = "deepep_ace_backend" if use_ace else "deepep_backend"
                emit({
                    "event": "parallel_groups",
                    "tensor_ranks": torch.distributed.get_process_group_ranks(mpu.get_tensor_model_parallel_group()),
                    "expert_ranks": torch.distributed.get_process_group_ranks(mpu.get_expert_model_parallel_group()),
                    "data_ranks": torch.distributed.get_process_group_ranks(mpu.get_data_parallel_group()),
                    "pipeline_ranks": torch.distributed.get_process_group_ranks(mpu.get_pipeline_model_parallel_group()),
                })
                self.trainer.benchmark_token_counts = []
                torch.musa.synchronize()
                self.start_ns = time.monotonic_ns()

            def on_step_begin(self):
                self.trainer.benchmark_token_counts = [] if self.count_tokens else None
                self.trainer.benchmark_image_grids = [] if datacomp_caption else None
                self.step_execution_counters = {}
                for name, counters, keys in (
                    ("caption_head", self.sparse_caption_head_counts, (
                        "main_calls", "main_projected_rows", "main_available_rows",
                        "mtp_calls", "mtp_projected_rows", "mtp_available_rows", "dense_fallback",
                    )),
                    ("sampled_moe", self.moe_row_stats, ("calls", "compact_calls", "total_rows")),
                    ("masked_gdn", self.masked_gdn_counts, (
                        "trimmed_calls", "kernel_sequence_rows", "available_sequence_rows", "fallback",
                    )),
                    ("masked_attention", self.sdpa_counts if trim_masked_attention else None, (
                        "sdpa", "trimmed_calls", "kernel_query_rows", "available_query_rows", "fallback",
                    )),
                ):
                    if counters is not None:
                        self.step_execution_counters[name] = (counters, {key: counters.get(key, 0) for key in keys})

            def on_step_end(self):
                counts = self.trainer.benchmark_token_counts or []
                grids = self.trainer.benchmark_image_grids or []
                self.trainer.benchmark_token_counts = None
                self.trainer.benchmark_image_grids = None
                torch.musa.synchronize()
                vision = {}
                if datacomp_caption:
                    shapes = torch.cat(grids).cpu().tolist() if grids else []
                    vision = {
                        "image_count": len(shapes),
                        "vision_patch_sum": sum(frames * height * width for frames, height, width in shapes),
                        "vision_patch_squared_sum": sum(frames * (height * width)**2 for frames, height, width in shapes),
                        "vision_merged_token_sum": sum(frames * height * width // 4 for frames, height, width in shapes),
                    }
                execution = {
                    name: {key: cumulative.get(key, 0) - initial for key, initial in before.items()}
                    for name, (cumulative, before) in self.step_execution_counters.items()
                }
                emit({
                    "event": "step_end",
                    "step": self.state.iteration,
                    "elapsed_ns": time.monotonic_ns() - self.start_ns,
                    "padded_input_tokens": sum(row[0] for row in counts),
                    "input_tokens": sum(int(row[1]) for row in counts),
                    "supervised_tokens": sum(int(row[2]) for row in counts),
                    **({
                        "packed_batches": len(counts),
                        "packed_sequences": sum(len(row[3]) for row in counts),
                        "packed_attention_tokens_squared": sum(
                            length * length for row in counts for length in row[3]
                        ),
                        "longest_attention_segment": max((max(row[3]) for row in counts), default=0),
                        "longest_pack": max((sum(row[3]) for row in counts), default=0),
                        "allocated_bytes": torch.musa.memory_allocated(),
                        "reserved_bytes": torch.musa.memory_reserved(),
                    } if self.args.packing else {}),
                    "peak_allocated_bytes": torch.musa.max_memory_allocated(),
                    "peak_reserved_bytes": torch.musa.max_memory_reserved(),
                    **vision,
                    **({"execution": execution} if execution else {}),
                })

            def on_log(self, logs):
                log_keys = ("loss", "grad_norm", "mtp_1_loss") if datacomp_caption else ("loss", "grad_norm")
                values = {key: float(logs[key]) for key in log_keys if key in logs}
                invalid = {key: repr(value) for key, value in values.items() if not math.isfinite(value)}
                if invalid:
                    emit({"event": "nonfinite_training_metric", "step": self.state.iteration, "metrics": invalid})
                    raise ValueError(f"Non-finite training metrics at step {self.state.iteration}: {invalid}")
                if values:
                    emit({"event": "log", "step": self.state.iteration, **values})

            def on_train_end(self):
                if trim_masked_attention and not self.sdpa_counts["trimmed_calls"]:
                    raise RuntimeError("Masked attention suffix trimming did not run.")
                if self.masked_gdn_counts is not None:
                    if not self.masked_gdn_counts["trimmed_calls"]:
                        raise RuntimeError("Masked GDN suffix trimming did not run.")
                    emit({"event": "masked_gdn_rows", **self.masked_gdn_counts})
                if self.moe_row_stats is not None:
                    if not self.moe_row_stats["compact_calls"]:
                        raise RuntimeError("Bridge did not compact padded MLP rows.")
                    emit({"event": "padding_free_mlp_rows", **self.moe_row_stats})
                if self.sparse_caption_head_counts and self.sparse_caption_head_counts.get("modules"):
                    if not (self.sparse_caption_head_counts["main_calls"] and self.sparse_caption_head_counts["mtp_calls"]):
                        raise RuntimeError("One or both sparse caption heads did not run.")
                    emit({"event": "sparse_caption_projection", **self.sparse_caption_head_counts})
                if self.masked_caption_ce_counts and self.masked_caption_ce_counts.get("modules"):
                    if not self.masked_caption_ce_counts["calls"]:
                        raise RuntimeError("Masked caption cross entropy did not run.")
                    emit({"event": "masked_caption_cross_entropy", **self.masked_caption_ce_counts})
                if fla_rmsnorm_counts is not None:
                    emit({"event": "fla_rmsnorm_backend", **fla_rmsnorm_counts})
                if te_rmsnorm_counts is not None:
                    emit({"event": "te_rmsnorm_backend", **te_rmsnorm_counts})
                if deferred_p2p_sends is not None:
                    emit({"event": "deferred_p2p_sends", **deferred_p2p_sends})
                if os.environ.get("QWEN36_DDP_GRADIENT_PRECHECK") == "1":
                    emit({"event": "ddp_gradient_prechecks", "models": [
                        {"steps": getattr(model, "_qwen36_prechecked_steps", 0),
                         "bucket_groups": getattr(model, "_qwen36_prechecked_bucket_groups", 0)}
                        for model in self.trainer.wrapped_models
                    ]})
                if self.te_wgrad_overlap_layers:
                    emit({
                        "event": "te_wgrad_overlap_calls",
                        "calls_by_layer": {
                            module.layer_number: getattr(module, "_qwen36_grouped_wgrad_calls", 0)
                            for module in self.te_wgrad_overlap_layers
                        },
                    })
                if self.expert_placement_counts is not None:
                    emit({"event": "expert_placement_calls", "calls_by_layer": self.expert_placement_counts})
                if elide_causal_mask:
                    emit({"event": "causal_mask_elision", **causal_mask_counts})
                if self.checkpoint_routing_counts is not None:
                    emit({"event": "checkpoint_routing", **self.checkpoint_routing_counts})
                if self.retained_activation_counts is not None:
                    emit({"event": "retained_decoder_layers", "calls_by_layer": self.retained_activation_counts})
                if self.replay_combine_counts is not None:
                    if not self.replay_combine_counts["skipped_calls"]:
                        raise RuntimeError("Replay combine was enabled but did not run.")
                    if os.environ.get("QWEN36_SKIP_REPLAY_MOE_TAIL") == "1":
                        counts = self.replay_combine_counts
                        if not counts["skipped_fc2_forward"] == counts["skipped_unpermute_forward"] == counts["skipped_calls"]:
                            raise RuntimeError("The routed expert tail was skipped only in some checkpoints.")
                    emit({"event": "replay_combine", **self.replay_combine_counts})
                    self.restore_activation_checkpoints()
                if self.mate_gdn_prefill_counts is not None:
                    if os.environ.get("QWEN36_MATE_GDN_SAVE_STATE") == "1":
                        counts = self.mate_gdn_prefill_counts
                        if not counts["mate_state_saved"] or counts["mate_state_saved"] != counts["mate_state_reused"]:
                            raise RuntimeError("MATE's checkpoint state was missing or not fully reused.")
                    emit({"event": "mate_gdn_prefill", **self.mate_gdn_prefill_counts})
                    self.restore_mate_gdn_prefill()
                if self.conv_adjoint_counts is not None:
                    emit({"event": "fla_packed_conv_adjoint", **self.conv_adjoint_counts})
                    self.restore_conv_adjoint()
                if self.gdn_backward_counts is not None:
                    emit({"event": "fla_gdn_backward_tuning", **self.gdn_backward_counts})
                    self.restore_gdn_backward()
                if self.sdpa_counts is not None:
                    emit({"event": "attention_backend", **self.sdpa_counts})
                if self.mate_wgrad_counts is not None:
                    if mate_wgrad_mode == "full" and not all(
                        self.mate_wgrad_counts[f"mate_{projection}_{phase}_direct"] > 0
                        for projection in ("fc1", "fc2") for phase in ("forward", "dgrad")
                    ):
                        raise RuntimeError("MATE forward or input-gradient projections did not run.")
                    emit({"event": "mate_wgrad_backend", **self.mate_wgrad_counts})
                if mate_layout_counts is not None:
                    emit({"event": "mate_wgrad_layout", **mate_layout_counts})
                if self.weighted_swiglu_counts is not None:
                    emit({"event": "weighted_swiglu_backend", **self.weighted_swiglu_counts})
                if self.fla_conv_counts is not None:
                    emit({"event": "gdn_short_conv_backend", **self.fla_conv_counts})
                if self.fla_grouped_counts is not None:
                    emit({"event": "gdn_grouped_backend", **self.fla_grouped_counts})
                if self.fla_kkt_counts is not None:
                    emit({"event": "gdn_kkt_backend", **self.fla_kkt_counts})
                if self.deepep_counts is not None:
                    emit({"event": self.deepep_event, **self.deepep_counts})
                if self.deepep_ace_replay_counts is not None:
                    emit({"event": "deepep_ace_replay", **self.deepep_ace_replay_counts})
                if self.te_permutation_prefix_counts is not None:
                    emit({"event": "te_permutation_prefix", **self.te_permutation_prefix_counts})
                if self.sparse_head_counts is not None:
                    emit({"event": "sparse_sft_head_backend", **self.sparse_head_counts})
                if os.environ.get("QWEN36_ADAM_MOMENTS") == "bf16":
                    optimizer = self.trainer.optimizer
                    components = getattr(optimizer, "chained_optimizers", [optimizer])
                    moment_bytes = {}
                    for part in components:
                        inner = getattr(part, "optimizer", None)
                        for state in getattr(inner, "state", {}).values():
                            for key in ("exp_avg", "exp_avg_sq"):
                                tensor = state.get(key)
                                if tensor is None:
                                    continue
                                if tensor.dtype != torch.bfloat16:
                                    raise RuntimeError(f"Expected BF16 {key}, found {tensor.dtype}.")
                                moment_bytes[key] = moment_bytes.get(key, 0) + tensor.numel() * tensor.element_size()
                    if set(moment_bytes) != {"exp_avg", "exp_avg_sq"}:
                        raise RuntimeError("Adam moment state did not initialize on this rank.")
                    emit({"event": "adam_moments", "dtype": "bf16", "bytes": moment_bytes})

        def prepare_batch(trainer, data, vp_stage=None):
            nonlocal causal_mask
            packed_lengths = tuple(data.get("seq_lens", ())) if trainer.args.packing else ()
            if packed_lengths:
                valid_tokens = sum(packed_lengths)
                length = trainer.args.packing_length
                if data["input_ids"].numel() != length or not 0 < valid_tokens <= length:
                    raise RuntimeError("Expected a fixed-length packed SFT batch.")
                # Give the padded tail its own sequence. The original positions and labels stay intact.
                for name in ("position_ids", "text_position_ids"):
                    positions = data.get(name)
                    if positions is not None and valid_tokens < length:
                        positions[..., valid_tokens:] = torch.arange(
                            length - valid_tokens, dtype=positions.dtype, device=positions.device
                        )
            valid = data.get("attention_mask_2d") if datacomp_mlp_rows is not None else None
            grids = getattr(trainer, "benchmark_image_grids", None)
            if (grids is not None and mpu.get_tensor_model_parallel_rank() == 0
                    and mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=vp_stage)):
                grid = data.get("image_grid_thw")
                if grid is None or grid.ndim != 2 or grid.shape[-1] != 3:
                    raise ValueError("Expected a per-image temporal/height/width grid for DataComp.")
                grids.append(grid.detach())
            counts = getattr(trainer, "benchmark_token_counts", None)
            if counts is not None and mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=vp_stage):
                if fingerprint_first_batch and trainer.state.iteration == 0 and not counts:
                    emit({
                        "event": "first_batch",
                        "sha256": {
                            name: hashlib.sha256(data[name].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                            for name in ("input_ids", "labels")
                        },
                    })
                mask = data.get("attention_mask_2d")
                labels = data.get("labels")
                if trainer.args.packing:
                    lengths = data.get("seq_lens")
                    if not lengths or labels is None or not 0 < sum(lengths) <= labels.numel():
                        raise RuntimeError("Expected Swift's packed sequence lengths and labels.")
                    counts.append((labels.numel(), sum(lengths), torch.count_nonzero(labels != -100), lengths))
                else:
                    if mask is None or mask.ndim != 2 or labels is None:
                        raise RuntimeError("Expected a two-dimensional valid-token mask and labels from Swift.")
                    counts.append((mask.numel(), torch.count_nonzero(mask), torch.count_nonzero(labels != -100), ()))
            implicit_causal_mask = data.pop("qwen36_implicit_causal_mask", False)
            if implicit_causal_mask:
                if not elide_causal_mask or data.get("attention_mask") is not None:
                    raise ValueError("An implicit causal mask requires a matching attention path.")
                causal_mask_counts["elided"] += 1
                causal_mask_counts["implicit"] = causal_mask_counts.get("implicit", 0) + 1
            elif elide_causal_mask:
                mask = data.get("attention_mask")
                if (
                    isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.dtype == torch.bool
                    and mask.shape == (4, 1, 4096, 4096)
                ):
                    if causal_mask is None:
                        causal_mask = torch.ones((1, 1, 4096, 4096), dtype=torch.bool, device="cpu").triu_(1)
                    if torch.equal(mask, causal_mask.expand_as(mask)):
                        data["attention_mask"] = None
                        causal_mask_counts["elided"] += 1
                    else:
                        causal_mask_counts["retained"] += 1
                else:
                    causal_mask_counts["retained"] += 1
            prepared = original_prepare_batch(trainer, data, vp_stage)
            if packed_lengths and attention_mode == "1" and trainer.args.context_parallel_size == 1:
                packed = prepared.get("packed_seq_params")
                if packed is None or packed.qkv_format != "thd":
                    raise RuntimeError("SFT packing lost its independent THD attention boundaries.")
                packed.qwen36_segment_lengths = packed_lengths
            if datacomp_mlp_rows is not None:
                datacomp_mlp_rows.register_batch(prepared.get("attention_mask"), valid)
            return prepared

        def get_data_collator(trainer):
            if datacomp_caption:
                return datacomp_get_data_collator(trainer)
            if trainer.args.packing:
                if not trainer.args.padding_free or trainer.args.context_parallel_size != 1:
                    raise ValueError("Fixed-length SFT packing requires padding-free attention and CP1.")
                return partial(trainer.template.data_collator, padding_to=trainer.args.packing_length)
            if not fixed_padding and not padding_multiple:
                return original_get_data_collator(trainer)
            if trainer.args.packing or trainer.args.padding_free:
                raise ValueError("Explicit padding requires packing=false and padding_free=false.")
            length = trainer.args.max_length
            if not isinstance(length, int) or length <= 0:
                raise ValueError("Explicit padding requires a positive max_length.")
            if padding_multiple:
                if length % padding_multiple or trainer.args.context_parallel_size != 1:
                    raise ValueError("Padding multiple must divide max_length and requires CP1.")
                emit({"event": "padding_multiple", "multiple": padding_multiple})
                # Swift's Megatron collator rounds the longest sample up to padding_to.
                return partial(trainer.template.data_collator, padding_to=padding_multiple)
            emit({"event": "fixed_padding", "length": length})
            return partial(trainer.template.data_collator, padding_to=length)

        def skip_save(trainer):
            emit({"event": "model_save_skipped", "step": trainer.state.iteration})

        def train_step_with_reporting(trainer, data_iterator):
            result = original_train_step(trainer, data_iterator)
            if defer_loss_reporting and mpu.is_pipeline_last_stage(ignore_virtual=True):
                from megatron_loss_reporting import reduce_reported_loss

                reduce_reported_loss(result[0])
            return result

        def routed_training_step(trainer, data_iterator):
            from megatron.core.transformer.moe.experts import TEGroupedMLP

            original_forward = TEGroupedMLP.forward
            routed_rows = []
            routed_expert_rows = []
            expert_layers = {}
            if audit_expert_load:
                from megatron.core.transformer.moe.moe_layer import MoELayer

                for model in trainer.unwrapped_models:
                    for module in model.modules():
                        if isinstance(module, MoELayer) and isinstance(module.experts, TEGroupedMLP):
                            expert_layers[module.experts] = (module.layer_number, module.local_expert_indices)
                if not expert_layers:
                    raise RuntimeError("Expected TE grouped experts in the routed-load audit.")

            def record_rows(module, permuted_local_hidden_states, *args, **kwargs):
                routed_rows.append(permuted_local_hidden_states.shape[0])
                if audit_expert_load:
                    layer, expert_ids = expert_layers[module]
                    tokens = kwargs["tokens_per_expert"] if "tokens_per_expert" in kwargs else args[0]
                    counts = tokens.detach().clone() if isinstance(tokens, torch.Tensor) else list(tokens)
                    routed_expert_rows.append((layer, expert_ids, counts))
                return original_forward(module, permuted_local_hidden_states, *args, **kwargs)

            TEGroupedMLP.forward = record_rows
            try:
                result = train_step_with_reporting(trainer, data_iterator)
            finally:
                TEGroupedMLP.forward = original_forward
            emit({"event": "routed_rows", "step": route_audit_step, "rows": routed_rows})
            if audit_expert_load:
                emit({
                    "event": "routed_expert_rows",
                    "step": route_audit_step,
                    "calls": [
                        {"layer": layer, "expert_ids": expert_ids,
                         "counts": counts.tolist() if isinstance(counts, torch.Tensor) else counts}
                        for layer, expert_ids, counts in routed_expert_rows
                    ],
                })
            return result

        def checked_train_step(trainer, data_iterator):
            nonlocal capture_routes
            step = trainer.state.iteration + 1
            capture_routes = step == route_sample_step and rank in route_sample_ranks
            run_step = routed_training_step if step == route_audit_step else train_step_with_reporting
            if step == audit_step:
                from profile_megatron_step import optimizer_placement

                emit(optimizer_placement(trainer))
            trace_path = None
            dispatch_calls = None
            with ExitStack() as observations:
                if step == profile_step and rank in profile_ranks:
                    if profile_mode == "ace-events":
                        from profile_megatron_step import capture_ace_events

                        trace_path = run / f"step{step}.rank{rank}.ace-events.json"
                        observations.enter_context(capture_ace_events(trace_path))
                    else:
                        from swift.megatron.trainers import base

                        from profile_megatron_step import capture_step

                        trace_path = run / f"step{step}.rank{rank}.json.gz"
                        observations.enter_context(capture_step(trainer, base, trace_path))
                if step == dispatch_audit_step:
                    from profile_megatron_step import time_deepep_dispatch

                    dispatch_calls = observations.enter_context(time_deepep_dispatch())
                result = run_step(trainer, data_iterator)
            if capture_routes:
                import numpy as np

                route_file = run / f"routes.step{step}.rank{rank}.npz"
                with route_file.open("xb") as stream:
                    np.savez(stream, **{str(layer): rows.cpu().numpy() for layer, rows in route_samples.items()})
                emit({"event": "expert_route_sample", "step": step, "file": route_file.name,
                      "layers": sorted(route_samples)})
                route_samples.clear()
                capture_routes = False
            if trace_path is not None:
                emit({"event": "trace_written", "step": step, "file": trace_path.name})
            if dispatch_calls is not None:
                emit({"event": "deepep_dispatch_host_timing", "step": step, "calls": dispatch_calls})
            if not result[-1]:
                raise RuntimeError(f"Megatron skipped optimizer update {step}")
            return result

        def prepare_model_processor(args, **kwargs):
            if kwargs.get("return_dummy_model"):
                # The image's MUSA device adapter bypasses the torch.device('meta') context.
                # Register the template-only model's parameters on meta explicitly.
                with init_empty_weights(include_buffers=False):
                    model, processor = original_model_processor(args, **kwargs)
                if any(parameter.device.type != "meta" for parameter in model.parameters()):
                    raise RuntimeError("The Swift template placeholder allocated real model weights.")
                return model, processor
            return original_model_processor(args, **kwargs)

        BaseMegatronTrainer._prepare_batch = prepare_batch
        BaseMegatronTrainer._get_data_collator = get_data_collator
        original_save = BaseMegatronTrainer.save_checkpoint
        if not save_checkpoints:
            BaseMegatronTrainer.save_checkpoint = skip_save
        BaseMegatronTrainer.train_step = checked_train_step
        MegatronSftArguments.get_model_processor = prepare_model_processor
        megatron_callbacks_map["qwen36_steps"] = StepMetrics
        restore_optimizer_keys = None
        if cpu_optimizer_gather:
            from megatron_optimizer_group_keys import install_cpu_optimizer_group_keys

            restore_optimizer_keys = install_cpu_optimizer_group_keys(BaseMegatronTrainer, emit)
        try:
            train_main([*sys.argv[1:], "--callbacks", "qwen36_steps"])
            if direct_wgrad is not None:
                if not direct_wgrad:
                    raise RuntimeError("The MUSA direct wgrad overlap path did not run.")
                emit({"event": "musa_ddp_direct_wgrad_counts", "calls_by_module": direct_wgrad})
            emit({"event": "run_end"})
        finally:
            if restore_optimizer_keys is not None:
                restore_optimizer_keys()
            BaseMegatronTrainer.save_checkpoint = original_save
            BaseMegatronTrainer._get_data_collator = original_get_data_collator
            if restore_mtp_transport is not None:
                restore_mtp_transport()
            if restore_expert_placement is not None:
                restore_expert_placement()
            if restore_wgrad_overlap is not None:
                restore_wgrad_overlap()
            if restore_mate_layout is not None:
                restore_mate_layout()


if __name__ == "__main__":
    main()
