"""Adapt the packed Qwen SFT bridge to Megatron's combined EP schedule."""

from functools import partial, wraps
from inspect import signature


class _PackedScheduleModel:
    def __init__(self, wrapper, embedding_positions, embedding_kwargs, block_kwargs, forwarded):
        self.wrapper = wrapper
        self.model = wrapper.language_model
        self.embedding_positions = embedding_positions
        self.embedding_kwargs = embedding_kwargs
        self.block_kwargs = block_kwargs
        self.forwarded = forwarded

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _preprocess(self, input_ids, position_ids, decoder_input=None, packed_seq_params=None, padding_mask=None):
        if decoder_input is None:
            from mcore_bridge.utils import reconstruct_tensor_cp

            input_ids = reconstruct_tensor_cp(input_ids, packed_seq_params, dim=1)
            self.embedding_kwargs.update(input_ids=input_ids, packed_seq_params=packed_seq_params)
            with self.wrapper._patch_word_embeddings(self.embedding_kwargs):
                decoder_input = self.model.embedding(
                    input_ids=input_ids, position_ids=self.embedding_positions,
                )
            self.block_kwargs.update(self.embedding_kwargs)
            self.block_kwargs.update(self.forwarded)
        decoded, _, rotary, cos, sin, offset = self.model._preprocess(
            input_ids=input_ids, position_ids=position_ids, decoder_input=decoder_input,
            packed_seq_params=packed_seq_params,
        )
        return decoded, rotary, cos, sin, offset, padding_mask


def _build_schedule_plan(
    wrapper, input_ids, position_ids, attention_mask=None, decoder_input=None, labels=None,
    packed_seq_params=None, runtime_gather_output=None, loss_mask=None, **inputs,
):
    from megatron.core.models.gpt.gpt_model import GPTModel

    config = wrapper.config
    if (
        not wrapper.training or not wrapper.pre_process
        or (
            config.tensor_model_parallel_size, config.expert_tensor_parallel_size,
            config.pipeline_model_parallel_size, config.context_parallel_size,
        ) != (1, 1, 1, 1)
        or not config.overlap_moe_expert_parallel_comm or config.delay_wgrad_compute
        or config.mtp_num_layers or config.sequence_parallel
        or inputs.get("inference_context") is not None or inputs.get("inference_params") is not None
        or packed_seq_params is None or packed_seq_params.qkv_format != "thd"
        or packed_seq_params.cu_seqlens_q is None or packed_seq_params.cu_seqlens_kv is None
        or labels is None
        or any(inputs.get(name) is not None and inputs[name].numel()
               for name in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"))
    ):
        raise ValueError("The EP overlap experiment requires packed PP1/TP1/ETP1/CP1 text SFT and eager wgrad.")

    forwarded = {key: inputs[key] for key in wrapper.language_model.extra_forward_keys}
    block_kwargs = dict(forwarded)
    embedding_positions = position_ids
    if config.position_embedding_type == "mrope" and position_ids.ndim == 2:
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    full_mask = attention_mask.get("full_attention") if isinstance(attention_mask, dict) else attention_mask
    padding_mask = full_mask.all(dim=(1, 2)).contiguous() if full_mask is not None else None
    model = _PackedScheduleModel(wrapper, embedding_positions, inputs, block_kwargs, forwarded)
    return GPTModel.build_schedule_plan(
        model, input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask,
        decoder_input=decoder_input, labels=labels, packed_seq_params=packed_seq_params,
        extra_block_kwargs=block_kwargs, runtime_gather_output=runtime_gather_output,
        loss_mask=loss_mask, padding_mask=padding_mask,
    )


def _keep_ace_owned_storage(emit):
    from megatron.core.pipeline_parallel.utils import ScheduleNode

    original = ScheduleNode._forward
    recorded = False

    @wraps(original)
    def forward(node, *inputs):
        nonlocal recorded
        if not node.free_input or node.name != "moe_combine":
            return original(node, *inputs)
        storages = [(tensor, tensor.untyped_storage()) for tensor in inputs if tensor is not None]
        if all(storage.resizable() for _, storage in storages):
            return original(node, *inputs)

        # ACE owns its registered staging buffer. Release only Torch-owned inputs.
        node.free_input = False
        try:
            output = original(node, *inputs)
        finally:
            node.free_input = True
        for tensor, storage in storages:
            tensor.record_stream(node.stream)
            if storage.resizable():
                storage.resize_(0)
        if not recorded:
            emit({"event": "packed_ep_preserved_ace_staging"})
            recorded = True
        return output

    ScheduleNode._forward = forward


def enable_packed_ep_schedule(emit):
    from mcore_bridge.model.mm_gpt_model import MultimodalGPTModel
    from mcore_bridge.model.mm_gpts.qwen3_5 import Qwen3_5MoeGatedDeltaNet
    from swift.megatron.trainers.trainer import MegatronTrainer

    original = MegatronTrainer.forward_step
    if hasattr(MultimodalGPTModel, "build_schedule_plan") or "return_schedule_plan" in signature(original).parameters:
        raise RuntimeError("Unexpected Megatron bridge schedule API.")
    _keep_ace_owned_storage(emit)
    recorded = False

    @wraps(original)
    def forward_step(trainer, data_iterator, model, return_schedule_plan=False):
        nonlocal recorded
        if not return_schedule_plan:
            return original(trainer, data_iterator, model)
        if trainer.args.task_type != "causal_lm" or not isinstance(model, MultimodalGPTModel):
            raise ValueError("The packed EP schedule requires the Qwen bridge and causal LM loss.")
        data = trainer.get_batch(data_iterator, model.vp_stage)
        loss_scale = data.pop("loss_scale", None)
        channels = data.pop("channel", None)
        plan = model.build_schedule_plan(**data)
        if not recorded:
            emit({"event": "packed_ep_schedule", "qkv_format": data["packed_seq_params"].qkv_format})
            recorded = True
        return plan, partial(
            trainer.loss_func, labels=data["labels"], loss_scale=loss_scale, channels=channels,
            packed_seq_params=data["packed_seq_params"],
        )

    MultimodalGPTModel.build_schedule_plan = _build_schedule_plan
    MegatronTrainer.forward_step = forward_step
    if not hasattr(Qwen3_5MoeGatedDeltaNet, "backward_dw"):
        def backward_dw(module):
            # Eager HF GDN projections accumulate their weight gradients in autograd.
            if module.config.delay_wgrad_compute:
                raise RuntimeError("The Hugging Face GDN cannot defer weight gradients.")

        Qwen3_5MoeGatedDeltaNet.backward_dw = backward_dw
