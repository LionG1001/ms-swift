"""Weighted SwiGLU for contiguous Qwen expert activations on MUSA."""

from collections import Counter
from copy import copy

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


@triton.jit
def _forward(x, probs, output, rows, TILE_ROWS: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.arange(0, WIDTH)
    pair = row[:, None] * (2 * WIDTH) + col[None, :]
    valid = row[:, None] < rows
    gate = tl.load(x + pair, valid, 0).to(tl.float32)
    up = tl.load(x + pair + WIDTH, valid, 0).to(tl.float32)
    prob = tl.load(probs + row, row < rows, 0)
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    # Preserve eager's BF16 boundaries around SiLU and the unweighted product.
    silu = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
    swiglu = (silu * up).to(tl.bfloat16).to(tl.float32)
    tl.store(output + row[:, None] * WIDTH + col[None, :], swiglu * prob[:, None], valid)


@triton.jit
def _backward(x, probs, dy, dx, dp, rows, TILE_ROWS: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    col = tl.arange(0, WIDTH)
    pair = row[:, None] * (2 * WIDTH) + col[None, :]
    valid = row[:, None] < rows
    gate = tl.load(x + pair, valid, 0).to(tl.float32)
    up = tl.load(x + pair + WIDTH, valid, 0).to(tl.float32)
    prob = tl.load(probs + row, row < rows, 0)
    grad = tl.load(dy + row[:, None] * WIDTH + col[None, :], valid, 0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    silu = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
    swiglu = (silu * up).to(tl.bfloat16).to(tl.float32)
    grad_swiglu = (grad * prob[:, None]).to(tl.bfloat16).to(tl.float32)
    grad_silu = (grad_swiglu * up).to(tl.bfloat16).to(tl.float32)
    derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(dx + pair, grad_silu * derivative, valid)
    tl.store(dx + pair + WIDTH, grad_swiglu * silu, valid)
    tl.store(dp + row, tl.sum(grad * swiglu, axis=1), row < rows)


class _WeightedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs):
        rows = x.shape[0]
        width = x.shape[1] // 2
        tile_rows = 8
        output = x.new_empty((rows, width))
        _forward[(triton.cdiv(rows, tile_rows),)](x, probs, output, rows, tile_rows, width)
        ctx.save_for_backward(x, probs)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, probs = ctx.saved_tensors
        rows = x.shape[0]
        width = x.shape[1] // 2
        tile_rows = 8
        input_grad = torch.empty_like(x)
        prob_grad = torch.empty_like(probs)
        _backward[(triton.cdiv(rows, tile_rows),)](
            x, probs, grad_output.contiguous(), input_grad, prob_grad, rows, tile_rows, width,
        )
        return input_grad, prob_grad


def _supports_fusion(x, probs):
    return (
        x.ndim == 2 and x.shape[1] == 1024 and 0 < x.shape[0] < 2**21
        and probs.shape == (x.shape[0], 1)
        and x.dtype == torch.bfloat16 and probs.dtype == torch.float32
        and x.device.type == "musa" and probs.device == x.device
        and x.is_contiguous() and probs.is_contiguous()
    )


def _eager(x, probs):
    gate, up = x.chunk(2, dim=-1)
    return ((F.silu(gate) * up) * probs).to(x.dtype)


def weighted_swiglu(x, probs):
    """Fuse the supported first-order training shape and use eager for other layouts."""
    if _supports_fusion(x, probs):
        return _WeightedSwiGLU.apply(x, probs)
    return _eager(x, probs)


def enable_weighted_swiglu(trainer):
    from megatron.core.transformer.moe import experts

    counts = Counter()
    original = experts.weighted_bias_swiglu_impl
    for model in trainer.unwrapped_models:
        for module in model.modules():
            if not isinstance(module, experts.TEGroupedMLP):
                continue
            config = module.config
            if (
                module.activation_func is not F.silu
                or not config.gated_linear_unit or config.moe_ffn_hidden_size != 512
                or config.params_dtype != torch.bfloat16 or config.moe_router_dtype != "fp32"
                or config.add_bias_linear or config.use_te_activation_func
                or config.activation_func_fp8_input_store or config.activation_func_clamp_value is not None
                or config.moe_mlp_glu_interleave_size is not None or config.glu_linear_offset != 0
                or config.expert_tensor_parallel_size != 1
            ):
                continue
            # Other MLP layers share the original config and keep their activation path.
            module.config = copy(config)
            module.config.bias_activation_fusion = True
            counts["modules"] += 1
    if not counts["modules"]:
        raise ValueError("No compatible expert SwiGLU module found.")

    def dispatch(x, bias, probs, fp8_input_store=False, clamp_value=None):
        if bias is not None or probs is None or fp8_input_store or clamp_value is not None:
            return original(x, bias, probs, fp8_input_store, clamp_value)
        if _supports_fusion(x, probs):
            counts["fused"] += 1
            return _WeightedSwiGLU.apply(x, probs)
        counts["eager"] += 1
        return _eager(x, probs)

    experts.weighted_bias_swiglu_impl = dispatch
    return counts
