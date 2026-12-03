"""Apply a static expert placement during a fresh Qwen benchmark load."""

import hashlib
import json
from functools import partial, wraps
from pathlib import Path


EXPERTS = 256
SUPPORTED_EP_SIZES = {4, 8}


def read_placements(path):
    content = Path(path).read_bytes()
    plan = json.loads(content)
    data = plan["old_ids_by_new_ep_rank"]
    if not data:
        raise ValueError("Expected at least one expert placement.")
    ep_size = plan.get("ep_size", len(next(iter(data.values()))))
    if ep_size not in SUPPORTED_EP_SIZES:
        raise ValueError("Expert placement requires EP4 or EP8.")
    placements = {}
    for layer, groups in data.items():
        ids = tuple(expert for group in groups for expert in group)
        if (
            len(groups) != ep_size or any(len(group) != EXPERTS // ep_size for group in groups)
            or sorted(ids) != list(range(EXPERTS)) or not 1 <= int(layer) <= 40
        ):
            raise ValueError(f"Invalid EP{ep_size} placement for layer {layer}.")
        placements[int(layer)] = ids
    return placements, ep_size, hashlib.sha256(content).hexdigest()


def remap_expert_weights(state, prefix, old_ids, lazy_tensor):
    remapped = dict(state)
    for projection in ("gate_up_proj", "down_proj"):
        grouped = remapped.pop(f"{prefix}experts.{projection}")
        for new_id, old_id in enumerate(old_ids):
            key = f"{prefix}experts.{new_id}.{projection}.weight"
            remapped[key] = lazy_tensor(loader=partial(grouped.load_slice, slice(old_id, old_id + 1)))
    return remapped


def install_expert_placement(path, emit, *, sample_route=None):
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import _DeepepManager
    from mcore_bridge.bridge.gpt_bridge import GPTBridge
    from mcore_bridge.utils.safetensors import LazyTensor

    placements, ep_size, digest = read_placements(path)
    original_load = GPTBridge._set_moe_state
    loaded_layers = set()

    @wraps(original_load)
    def load(bridge, mg_mlp, hf_state_dict, hf_prefix, layer_idx, to_mcore, is_mtp=False):
        layer = layer_idx + 1
        if layer in placements and not is_mtp:
            if (
                not to_mcore or bridge.model_type != "qwen3_5_moe" or bridge.ep_size != ep_size
                or bridge.config.fp8 or bridge.config.fp4 or bridge.config.add_bias_linear
                or mg_mlp.layer_number != layer
            ):
                raise ValueError(f"Expert placement requires a fresh BF16 Qwen3.5-MoE EP{ep_size} benchmark load.")
            state = remap_expert_weights(hf_state_dict, hf_prefix, placements[layer], LazyTensor)
            result = original_load(bridge, mg_mlp, state, hf_prefix, layer_idx, to_mcore, is_mtp=is_mtp)
            loaded_layers.add(layer)
            return result
        return original_load(bridge, mg_mlp, hf_state_dict, hf_prefix, layer_idx, to_mcore, is_mtp=is_mtp)

    def configure_dispatch(trainer):
        import torch

        def wrap(manager, old_ids, layer):
            dispatch = manager.dispatch
            physical_ids = [0] * EXPERTS
            for new_id, old_id in enumerate(old_ids):
                physical_ids[old_id] = new_id
            lookup = None

            @wraps(dispatch)
            def dispatch_physical_experts(*args, **kwargs):
                nonlocal lookup
                indices = manager.token_indices
                if sample_route is not None:
                    sample_route(layer, indices)
                if lookup is None:
                    # The final entry preserves DeepEP's -1 marker for dropped routes.
                    lookup = torch.tensor([*physical_ids, -1], dtype=indices.dtype, device=indices.device)
                # The compiled dispatcher preprocess keeps the logical top-k unchanged.
                manager.token_indices = lookup[indices]
                try:
                    result = dispatch(*args, **kwargs)
                finally:
                    manager.token_indices = indices
                counts[layer] = counts.get(layer, 0) + 1
                return result

            manager.dispatch = dispatch_physical_experts

        counts = {}
        configured = set()
        for model in trainer.unwrapped_models:
            for module in model.modules():
                if not isinstance(module, MoELayer) or module.layer_number not in placements:
                    continue
                layer = module.layer_number
                dispatcher = module.token_dispatcher
                manager = dispatcher._comm_manager
                if dispatcher.tp_size != 1 or dispatcher.ep_size != ep_size or not isinstance(manager, _DeepepManager):
                    raise ValueError(f"Expert placement requires TP1 and the DeepEP EP{ep_size} dispatcher.")
                wrap(manager, placements[layer], layer)
                configured.add(layer)
        if configured != loaded_layers:
            raise RuntimeError(f"Expert placement layers differ between weights and dispatcher: {loaded_layers} / {configured}.")
        emit({"event": "expert_placement", "layers": sorted(configured), "ep_size": ep_size, "sha256": digest})
        return counts

    GPTBridge._set_moe_state = load

    def restore():
        GPTBridge._set_moe_state = original_load

    return configure_dispatch, restore
