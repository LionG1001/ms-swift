"""Fuse the gradient of the identity branch into the RMSNorm input gradient.

Only for the Omni decoder's unbranched BF16 pre-norm blocks with zero dropout.
Each addition owns a separate ticket. The output hook passes the identity
gradient to the norm on the main path. The input hook checks its consumption
before that gradient crosses the layer boundary. There is no step-global
assumption about the order of the microbatches.
"""
import atexit
import os
from collections import Counter
from functools import wraps

import torch

pending = {}
counts = Counter()
SHAPE = (8192, 2, 2048)


def key(x, name):
    return x.device, x.data_ptr(), name


def attach(x, y, name):
    identity = key(x, name)
    # Keep no tensor references beyond backward. Pointers may be reused
    # after both branches of this specific operation have completed.
    ticket = [0]

    def submit(grad):
        if (ticket[0] != 0 or identity in pending or grad.shape != SHAPE or grad.dtype != torch.bfloat16
                or grad.device != identity[0] or not grad.is_contiguous() or torch.is_grad_enabled()):
            raise RuntimeError('Residual gradient does not meet the single-use BF16 contract')
        ticket[0] = 1
        pending[identity] = (ticket, grad)
        counts['submit_' + name] += 1
        return grad

    def check(grad):
        if ticket[0] != 2 or grad is None:
            raise RuntimeError(f'Missing residual contribution for {name}, state={ticket[0]}')
        ticket[0] = 3
        counts['checked_' + name] += 1
        return grad

    x.register_hook(check)
    y.register_hook(submit)
    return y


def add_hook(bda, name):

    @wraps(bda)
    def factory(*args, **kwargs):
        ordinary = bda(*args, **kwargs)

        def compute(pair, residual, dropout):
            if (not torch.is_grad_enabled() or dropout or len(pair) != 2 or pair[1] is not None
                    or any(v is None or v.dtype != torch.bfloat16 or v.shape != SHAPE or not v.requires_grad
                           or not v.is_contiguous() for v in (pair[0], residual)) or pair[0].device != residual.device
                    or residual.device.type != 'musa'):
                counts['skip_' + name] += 1
                return ordinary(pair, residual, dropout)
            if name == 'basic' and os.environ.get('QWEN_FOLD_RESIDUAL') == '1':
                from qwen_fold_residual import consume
                result = consume(ordinary, pair, residual, dropout)
            else:
                result = ordinary(pair, residual.detach(), dropout)
            if not result.requires_grad:
                raise RuntimeError('Missing main path of residual branch')
            return attach(residual, result, name)

        return compute

    return factory


def consume(x, name):
    pair = pending.pop(key(x, name), None)
    if pair is None:
        return None
    ticket, dy = pair
    if ticket[0] != 1 or dy.numel() != x.numel():
        raise RuntimeError('Invalid RMSNorm gradient ticket')
    ticket[0] = 2
    counts['fused_' + name] += 1
    return dy


def verify(name, actual, compare, identity):
    label = 'exact_' + name
    if counts[label] >= 8:
        return
    dx, dw = actual
    base, gamma = compare()
    total = identity.reshape_as(base) + base
    for a, b in ((total, dx), (gamma, dw)):
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            raise RuntimeError('Fused residual gradient mismatch for ' + name)
    counts[label] += 1


def install():
    from mcore_bridge.model.modules.transformer_layer import TransformerLayer
    original = TransformerLayer.forward
    if os.environ.get('QWEN_FOLD_RESIDUAL') == '1':
        from qwen_fold_residual import install as fold_install
        fold_install(TransformerLayer)
    rank = os.environ.get('RANK', '?')

    @wraps(original)
    def forward(self, *args, **kwargs):
        c = self.config
        if (self.training and self.is_moe_layer and c.num_layers == 48 and 1 <= self.layer_number < 48
                and not getattr(self, '_qwen_residual', False) and c.tensor_model_parallel_size == 1
                and not (c.hidden_dropout or c.attention_dropout or c.fp32_residual_connection or c.mtp_num_layers
                         or c.add_bias_linear or c.mlp_padding_free or c.fp8 or c.fp4 or c.moe_aux_loss_coeff
                         or c.moe_z_loss_coeff)):
            self.self_attn_bda = add_hook(self.self_attn_bda, 'projection')
            self.mlp_bda = add_hook(self.mlp_bda, 'basic')
            self._qwen_residual = True
        return original(self, *args, **kwargs)

    TransformerLayer.forward = forward
    atexit.register(
        lambda: print(f'QWEN_RESIDUAL rank={rank} pending={len(pending)} counts={dict(counts)}', flush=True))
