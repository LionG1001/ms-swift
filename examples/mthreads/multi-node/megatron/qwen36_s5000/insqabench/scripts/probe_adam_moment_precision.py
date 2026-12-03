#!/usr/bin/env python3
"""Check state dtypes and parameter drift for the image's precision-aware FusedAdam."""

import argparse
import json
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--numel", type=int, default=4 * 1024 * 1024)
    args = parser.parse_args()
    if args.steps < 16 or args.numel < 4096:
        parser.error("Use at least 16 steps and 4,096 elements.")

    import musa_patch  # noqa: F401
    import torch
    from transformer_engine.pytorch.optimizers import FusedAdam

    device = torch.device("musa", args.device)
    torch.musa.set_device(device)
    rng = torch.Generator().manual_seed(20261202)
    seed = torch.randn(args.numel, generator=rng).mul_(0.02).to(device)
    torch.musa.manual_seed_all(20261202)

    choices = {
        "fp32": (torch.float32, torch.float32),
        "bf16_first": (torch.bfloat16, torch.float32),
        "bf16_both": (torch.bfloat16, torch.bfloat16),
    }
    params, optimizers, times = {}, {}, {}
    for mode, (m_dtype, v_dtype) in choices.items():
        param = torch.nn.Parameter(seed.detach().clone())
        params[mode] = param
        optimizers[mode] = FusedAdam(
            [param], lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
            exp_avg_dtype=m_dtype, exp_avg_sq_dtype=v_dtype, use_decoupled_grad=True,
        )
        times[mode] = []

    # Include persistent, sign-changing and low-magnitude rows in the BF16 gradients.
    amplitude = torch.logspace(-6, -1, args.numel, dtype=torch.float32, device=device)
    persistent = torch.randn(args.numel, dtype=torch.float32, device=device) * amplitude
    for step in range(args.steps):
        noise = torch.randn_like(persistent) * amplitude
        grad = (persistent * (0.3 if step % 2 == 0 else -0.1) + noise).bfloat16()
        names = list(choices)
        for mode in names[step % len(names):] + names[:step % len(names)]:
            param = params[mode]
            param.decoupled_grad = grad.detach().clone()
            begin, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
            begin.record()
            optimizers[mode].step()
            end.record()
            end.synchronize()
            if step >= 10:
                times[mode].append(begin.elapsed_time(end))

    result = {}
    expected_end = params["fp32"].detach()
    expected_update = expected_end - seed
    for mode, (m_dtype, v_dtype) in choices.items():
        param = params[mode]
        state = optimizers[mode].state[param]
        m, v = state["exp_avg"], state["exp_avg_sq"]
        if (m.dtype != m_dtype or v.dtype != v_dtype or param.dtype != torch.float32
                or not torch.isfinite(param).all() or not torch.isfinite(m).all()
                or not torch.isfinite(v).all()):
            raise RuntimeError(f"Optimizer state or parameter dtype mismatch for {mode}.")
        difference = param.detach() - expected_end
        result[mode] = {
            "moment_dtypes": [str(m.dtype), str(v.dtype)],
            "moment_bytes": m.numel() * m.element_size() + v.numel() * v.element_size(),
            "relative_l2_of_update_difference": float(difference.norm() / expected_update.norm()),
            "max_parameter_absolute_difference": float(difference.abs().max()),
            "median_optimizer_ms": median(times[mode]),
        }
    print(json.dumps({"steps": args.steps, "numel": args.numel, "results": result},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
