"""Capture one real InsQABench GDN input and compare packed KKT on a MUSA card."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def capture_first_gdn(trainer, output):
    import torch
    from mcore_bridge.model.mm_gpts.qwen3_5 import Qwen3_5MoeGatedDeltaNet

    first_gdn = next(
        (module for model in trainer.unwrapped_models for module in model.modules()
         if isinstance(module, Qwen3_5MoeGatedDeltaNet)),
        None,
    )
    if first_gdn is None:
        raise RuntimeError("Expected a Bridge Qwen GDN on rank 0.")

    def capture(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        packed = kwargs.get("packed_seq_params")
        if (packed is None or packed.qkv_format != "thd" or packed.cu_seqlens_q is None
                or hidden.shape != (16384, 1, 2048) or hidden.dtype != torch.bfloat16):
            raise RuntimeError("Expected the real BF16 THD 16K GDN input on rank 0.")
        temporary = output.with_suffix(".pt.tmp")
        torch.save({
            "hidden": hidden.detach().transpose(0, 1).cpu().contiguous(),
            "cu_seqlens": packed.cu_seqlens_q.detach().cpu().contiguous(),
            "layer": module.layer_idx,
        }, temporary)
        temporary.replace(output)
        hook.remove()

    hook = first_gdn.register_forward_pre_hook(capture, with_kwargs=True)


def load_gdn(model_path, layer, device):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

    config = json.loads((model_path / "config.json").read_text())["text_config"]
    if not 0 <= layer < len(config["layer_types"]) or config["layer_types"][layer] != "linear_attention":
        raise ValueError("The capture must refer to a Qwen GDN layer.")
    module = Qwen3_5MoeGatedDeltaNet(Qwen3_5MoeTextConfig(**config), layer)
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.linear_attn."
    by_shard = defaultdict(list)
    for name in module.state_dict():
        by_shard[index[prefix + name]].append(name)
    state = {}
    for shard, names in by_shard.items():
        with safe_open(model_path / shard, framework="pt", device="cpu") as weights:
            state.update({name: weights.get_tensor(prefix + name) for name in names})
    module.to(device=device, dtype=torch.bfloat16)
    module.load_state_dict(state, strict=True)
    return module.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    from megatron_musa_stream_autotune import use_musa_stream_autotune

    use_musa_stream_autotune()
    import musa_patch  # noqa: F401
    import torch
    import fla.ops.gated_delta_rule.chunk as gdn
    from benchmark_fla import enable_fla_gated_rmsnorm, enable_fla_separate_kkt

    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    hidden_cpu, cu_cpu = capture["hidden"], capture["cu_seqlens"]
    if (hidden_cpu.shape != (1, 16384, 2048) or hidden_cpu.dtype != torch.bfloat16
            or cu_cpu.ndim != 1 or cu_cpu.dtype not in (torch.int32, torch.int64) or cu_cpu.numel() < 3
            or int(cu_cpu[0]) != 0 or int(cu_cpu[-1]) != 16384 or not bool((cu_cpu.diff() > 0).all())):
        raise ValueError("Expected the captured 16K hidden states and original segment boundaries.")

    device = torch.device("musa", args.device)
    torch.musa.set_device(device)
    layer = load_gdn(args.model, capture["layer"], device)
    hidden = hidden_cpu.to(device).requires_grad_()
    cu = cu_cpu.to(device)
    generator = torch.Generator().manual_seed(20261201)
    dy = torch.randn(hidden.shape, dtype=hidden.dtype, generator=generator).to(device)
    names = ["output", "hidden_grad", *(name for name, _ in layer.named_parameters())]
    parameters = (hidden, *layer.parameters())

    enable_fla_gated_rmsnorm(lambda event: None)
    original = gdn.chunk_gated_delta_rule_fwd_intra
    counts = enable_fla_separate_kkt(packed=True)
    separate = gdn.chunk_gated_delta_rule_fwd_intra
    variants = (("fused", original), ("packed_separate", separate))

    def evaluate(path):
        gdn.chunk_gated_delta_rule_fwd_intra = path
        output = layer(hidden_states=hidden, cu_seq_lens_q=cu)
        return output.detach(), *torch.autograd.grad(output, parameters, dy)

    def on_cpu(path):
        return tuple(tensor.detach().cpu().float() for tensor in evaluate(path))

    try:
        expected = on_cpu(original)
        actual = on_cpu(separate)
        errors = {}
        for name, left, right in zip(names, expected, actual, strict=True):
            delta = right - left
            errors[name] = {
                "relative_l2": float(delta.norm() / left.norm().clamp_min(1e-12)),
                "max_abs": float(delta.abs().max()),
            }
        if (not counts["separate_packed"] or counts["native"]
                or any(not all(map(math.isfinite, error.values())) or error["relative_l2"] > 0.02
                       for error in errors.values())):
            print(json.dumps({"errors": errors, "backend": dict(counts)}), flush=True)
            raise RuntimeError("The real packed GDN comparison failed the path or numerical checks.")
        del expected, actual

        for _ in range(2):
            for _, path in variants:
                evaluate(path)
        torch.musa.synchronize()

        times = {name: [] for name, _ in variants}
        peak = dict.fromkeys(times, 0)
        for iteration in range(6):
            order = variants if iteration % 2 == 0 else reversed(variants)
            for name, path in order:
                begin, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
                allocated = torch.musa.memory_allocated()
                torch.musa.reset_peak_memory_stats()
                begin.record()
                result = evaluate(path)
                end.record()
                end.synchronize()
                times[name].append(begin.elapsed_time(end))
                peak[name] = max(peak[name], torch.musa.max_memory_allocated() - allocated)
                del result
    finally:
        gdn.chunk_gated_delta_rule_fwd_intra = original

    if counts["native"] or counts["separate_packed"] < 9:
        raise RuntimeError("One or more timed calls did not use packed separate KKT.")
    print(json.dumps({
        "layer": capture["layer"], "segment_lengths": cu_cpu.diff().tolist(),
        "shape": list(hidden.shape), "relative_tolerance": 0.02,
        "forward_and_gradients": errors, "backend": dict(counts),
        "timings": {name: {"device_ms": samples, "median_ms": median(samples), "peak_extra_bytes": peak[name]}
                    for name, samples in times.items()},
    }, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
