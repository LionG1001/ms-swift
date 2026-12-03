"""Use MATE for the Qwen expert weight gradients that match the pinned TE ABI."""

from collections import Counter, OrderedDict, defaultdict
from functools import wraps


_EXPERT_SHAPES = {(1024, 2048): "fc1", (2048, 512): "fc2"}
_GRADIENT_SLOT = "_qwen36_mate_gradient_slot"


def enable_mate_wgrad_layout():
    """Keep each fused expert projection's gradient slots in logical expert order."""
    import torch
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from transformer_engine.pytorch.module.grouped_linear import GroupedLinear

    counts = Counter()
    original_init = GroupedLinear.__init__
    original_layout = DistributedOptimizer._compute_per_buffer_param_layout

    @wraps(original_init)
    def tagged_init(module, *args, **kwargs):
        original_init(module, *args, **kwargs)
        shape = (module.out_features, module.in_features)
        if (
            module.num_gemms not in (32, 64) or shape not in _EXPERT_SHAPES
            or not module.fuse_wgrad_accumulation or module.use_bias
            or module.primary_weights_in_fp8
        ):
            return
        weights = [getattr(module, f"weight{i}", None) for i in range(module.num_gemms)]
        if any(weight is None or tuple(weight.shape) != shape or weight.dtype != torch.bfloat16
               for weight in weights):
            return
        group = object()
        for index, weight in enumerate(weights):
            setattr(weight, _GRADIENT_SLOT, (group, index, len(weights), shape))
        counts[f"tagged_{_EXPERT_SHAPES[shape]}"] += 1

    @wraps(original_layout)
    def ordered_layout(params, *args, **kwargs):
        layout = original_layout(params, *args, **kwargs)
        groups = defaultdict(list)
        for param in params:
            slot = getattr(param, _GRADIENT_SLOT, None)
            if slot is not None:
                token, index, expected, shape = slot
                groups[token].append((index, expected, shape, param))

        mapping = layout.param_index_map
        for group in groups.values():
            group.sort(key=lambda value: value[0])
            expected = group[0][1]
            shape = group[0][2]
            members = [param for _, _, _, param in group]
            projection = _EXPERT_SHAPES[shape]
            if (
                [index for index, _, _, _ in group] != list(range(expected))
                or any(param.device.type != "musa" or getattr(param, "allreduce", True)
                       or param.dtype != torch.bfloat16 or tuple(param.shape) != shape for param in members)
            ):
                counts[f"skipped_{projection}"] += 1
                continue
            slots = sorted(mapping[param] for param in members)
            size = members[0].numel()
            # Preserve the original bucket, its alignment, its size, and parameter identity.
            if (
                len({bucket for _, _, bucket in slots}) != 1
                or any(end - start != size for start, end, _ in slots)
                or any(left[1] != right[0] for left, right in zip(slots, slots[1:]))
            ):
                counts[f"skipped_{projection}"] += 1
                continue
            for param, slot in zip(members, slots, strict=True):
                mapping[param] = slot
            counts[f"ordered_{projection}"] += 1
        return layout

    GroupedLinear.__init__ = tagged_init
    DistributedOptimizer._compute_per_buffer_param_layout = staticmethod(ordered_layout)

    def restore():
        GroupedLinear.__init__ = original_init
        DistributedOptimizer._compute_per_buffer_param_layout = staticmethod(original_layout)

    return counts, restore


def enable_mate_wgrad(*, direct_only=False, include_forward_and_dgrad=False, replay_fc2_skip=None, cache_splits=False):
    import torch
    from mate.gemm import ragged_k_moe_gemm_16bit, ragged_m_moe_gemm_16bit
    from musa_patch.mate_fc2_wgrad import _joined_rows, _stacked_outputs
    from transformer_engine.pytorch.cpp_extensions import gemm
    from transformer_engine.pytorch.module import grouped_linear

    original = grouped_linear.general_grouped_gemm
    counts = Counter()
    split_cache = OrderedDict()

    def device_splits(rows, device):
        if not cache_splits:
            return torch.tensor(rows, dtype=torch.int32, device=device)
        key = (device, torch.musa.current_stream(device).musa_stream, tuple(rows))
        metadata = split_cache.get(key)
        if metadata is None:
            metadata = torch.tensor(rows, dtype=torch.int32, device=device)
            split_cache[key] = metadata
            if len(split_cache) > 128:
                split_cache.popitem(last=False)
            counts["split_metadata_cache_misses"] += 1
        else:
            if not counts["split_metadata_cache_hits"]:
                if metadata.cpu().tolist() != list(rows):
                    raise RuntimeError("MATE modified the cached expert token counts.")
            split_cache.move_to_end(key)
            counts["split_metadata_cache_hits"] += 1
        return metadata

    def run_ragged_m(weights, parts, results, quantizers, output_dtype, layout, splits):
        if (len(weights) != 32 or len(parts) != 32 or len(results) != 1 or output_dtype != torch.bfloat16
                or not isinstance(quantizers, (tuple, list)) or any(q is not None for q in quantizers)
                or not isinstance(splits, (tuple, list)) or len(splits) != 32):
            return False
        shape = tuple(weights[0].shape)
        projection = _EXPERT_SHAPES.get(shape)
        output, = results
        if projection is None or output.device.type != "musa" or output.dtype != torch.bfloat16:
            return False
        input_width, output_width = (shape[1], shape[0]) if layout == "TN" else shape
        if (output.shape != (sum(splits), output_width) or not output.is_contiguous()
                or not all(w.shape == shape and w.dtype == output.dtype and w.device == output.device for w in weights)
                or any(p.shape != (rows, input_width) or p.dtype != output.dtype or p.device != output.device
                       for p, rows in zip(parts, splits, strict=True))):
            return False
        stacked_weights = _stacked_outputs(weights, torch)
        joined_input = _joined_rows(parts, torch)
        phase = "forward" if layout == "TN" else "dgrad"
        if stacked_weights is None or joined_input is None:
            counts[f"te_{projection}_{phase}_layout"] += 1
            return False
        # The replay-only unpermute rebuilds autograd using the saved row map.
        if replay_fc2_skip and projection == "fc2" and phase == "forward" and replay_fc2_skip():
            return True
        metadata = device_splits(splits, output.device)
        kwargs = {"major_b_mode": "N"} if layout == "NN" else {}
        ragged_m_moe_gemm_16bit(joined_input, stacked_weights, metadata, output,
                                gemm_mode="per_expert", **kwargs)
        counts[f"mate_{projection}_{phase}_direct"] += 1
        return True

    @wraps(original)
    def grouped(a, b, out, *args, **kwargs):
        layout = kwargs.get("layout", "TN")
        if (include_forward_and_dgrad and layout in ("TN", "NN") and len(args) == 2
                and kwargs.get("single_output") and not any(
                    kwargs.get(key) for key in ("use_bias", "gelu", "accumulate", "D_dtype")
                )
                and run_ragged_m(a, b, out, *args, layout, kwargs.get("m_splits"))):
            empty = gemm._empty_tensor()
            return out, [empty] * len(a), [empty] * len(a)
        if (
            args or kwargs.get("layout") != "NT" or not kwargs.get("grad")
            or not isinstance(out, (list, tuple)) or len(out) not in (32, 64)
        ):
            return original(a, b, out, *args, **kwargs)
        shape = tuple(out[0].shape)
        experts = len(out)
        dtype = out[0].dtype
        projection = _EXPERT_SHAPES.get(shape)
        rows = kwargs.get("m_splits")
        if (
            projection is None or not isinstance(rows, (tuple, list)) or len(rows) != experts
            or len(a) != experts or len(b) != experts or not any(rows)
            or any(kwargs.get(name) for name in ("use_bias", "gelu", "single_output", "D_dtype"))
            or out[0].device.type not in ("musa", "privateuseone")
            or dtype not in (torch.float32, torch.bfloat16)
            or any(p.dtype != dtype or p.device != out[0].device or p.shape != out[0].shape
                   or not p.is_contiguous() for p in out)
        ):
            counts["te_unsupported"] += 1
            return original(a, b, out, *args, **kwargs)
        if any(x.shape[0] != size or y.shape[0] != size for x, y, size in zip(a, b, rows, strict=True)):
            counts["te_token_counts"] += 1
            return original(a, b, out, *args, **kwargs)
        hidden, output_grad = _joined_rows(a, torch), _joined_rows(b, torch)
        if (
            hidden is None or output_grad is None or hidden.shape[1] != shape[1]
            or output_grad.shape[1] != shape[0]
            or any(t.device != out[0].device or t.dtype != torch.bfloat16 for t in (hidden, output_grad))
        ):
            counts["te_layout"] += 1
            return original(a, b, out, *args, **kwargs)

        splits = device_splits(rows, hidden.device)
        accumulate = kwargs.get("accumulate", False)
        destination = _stacked_outputs(out, torch)
        if destination is None:
            if direct_only:
                counts[f"te_{projection}_output_layout"] += 1
                return original(a, b, out, *args, **kwargs)
            destination = out[0].new_zeros((experts, *shape))
            ragged_k_moe_gemm_16bit(output_grad, hidden, splits, destination)
            shards = tuple(destination.unbind())
            if accumulate:
                torch._foreach_add_(out, shards)
            else:
                torch._foreach_copy_(out, shards)
            counts[f"mate_{projection}_scratch"] += 1
        else:
            if not accumulate:
                destination.zero_()
            ragged_k_moe_gemm_16bit(output_grad, hidden, splits, destination)
            counts[f"mate_{projection}_direct"] += 1
        empty = gemm._empty_tensor()
        return out, [empty] * len(out), [empty] * len(out)

    grouped_linear.general_grouped_gemm = grouped
    return counts
