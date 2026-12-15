"""Keep the router's logical expert IDs while balancing physical EP ownership."""

import json
import re
from functools import wraps
from pathlib import Path


def read_placement(path):
    data = json.loads(path.read_text())
    if set(data) != {str(layer) for layer in range(48)}:
        raise ValueError('Expected placements for all 48 Omni Thinker layers')
    layers = tuple(tuple(data[str(layer)]) for layer in range(48))
    for order in layers:
        if any(type(expert) is not int for expert in order) or sorted(order) != list(range(128)):
            raise ValueError('Each layer must specify a permutation of the 128 expert IDs')
    return layers


def rekey_experts(state, prefix, destinations):
    expert_prefix = f"{prefix}experts."
    pattern = re.compile(rf"{re.escape(expert_prefix)}(\d+)(\..+)")
    for logical_id in range(len(destinations)):
        for projection in ('gate_proj', 'up_proj', 'down_proj'):
            if f"{expert_prefix}{logical_id}.{projection}.weight" not in state:
                raise ValueError(f"Expected ungrouped Omni expert weights for {expert_prefix}{logical_id}")
    remapped = {}
    for name, tensor in state.items():
        match = pattern.fullmatch(name)
        if match is not None:
            source = int(match[1])
            name = f"{expert_prefix}{destinations[source]}{match[2]}"
        remapped[name] = tensor
    return remapped


def install():
    import torch
    from mcore_bridge.bridge.gpt_bridge import GPTBridge
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAllGatherTokenDispatcher

    orders = read_placement(Path(__file__).with_suffix('.json'))
    inverse_orders = tuple(tuple(sorted(range(128), key=order.__getitem__)) for order in orders)
    set_layer_number = MoELayer.set_layer_number
    set_moe_state = GPTBridge._set_moe_state

    @wraps(set_layer_number)
    def assign_layer_number(self, layer_number):
        set_layer_number(self, layer_number)
        dispatcher = self.token_dispatcher
        if (dispatcher.ep_size != 4 or self.config.num_moe_experts != 128 or self.config.num_layers != len(orders)):
            raise ValueError('Omni expert placement requires the 48-layer Thinker with EP4')
        if not 1 <= layer_number <= len(orders):
            raise ValueError(f"Unexpected Omni MoE layer number {layer_number}")
        if isinstance(dispatcher, MoEAllGatherTokenDispatcher) and not self.config.moe_permute_fusion:
            order = orders[layer_number - 1]
            dispatcher._physical36 = order
            dispatcher._logical36 = inverse_orders[layer_number - 1]
            dispatcher._qwen_logical_experts = tuple(order[slot] for slot in dispatcher.local_expert_indices)
            dispatcher._qwen_logical_expert_index = None
        else:
            raise ValueError('Omni expert placement requires the verified AllGather dispatcher')

    @wraps(set_moe_state)
    def convert(self, mg_mlp, hf_state_dict, hf_prefix, layer_idx, to_mcore, is_mtp=False):
        if self.model_type != 'qwen3_omni_moe' or is_mtp or self._peft_format or self.config.fp8_param:
            raise ValueError('Omni expert placement requires full-parameter BF16 Omni Thinker weights')
        if mg_mlp is not None and mg_mlp.layer_number != layer_idx + 1:
            raise ValueError('Checkpoint and dispatcher layer numbers differ')
        if to_mcore:
            hf_state_dict = rekey_experts(hf_state_dict, hf_prefix, inverse_orders[layer_idx])
        state = set_moe_state(self, mg_mlp, hf_state_dict, hf_prefix, layer_idx, to_mcore, is_mtp)
        if not to_mcore and state:
            return rekey_experts(state, hf_prefix, orders[layer_idx])
        return state

    MoELayer.set_layer_number = assign_layer_number
    GPTBridge._set_moe_state = convert
