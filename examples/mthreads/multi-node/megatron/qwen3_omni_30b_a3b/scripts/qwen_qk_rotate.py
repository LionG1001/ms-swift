"""Retain TE forward and fuse inverse rotation with Q/K RMSNorm backward."""
import atexit
import os
import torch
import triton
import triton.language as tl
from contextvars import ContextVar
from functools import wraps
from qwen_flat_qk import _project_qkv, _qk_grad
from qwen_mrope import _paired_results, coefficients, rotate_pairs
from qwen_runtime import VERIFY_WARMUP


@triton.jit
def _fused_norm(x,
                gamma,
                inv_rms,
                grad,
                packed_grad,
                partials,
                cos,
                sin,
                BATCH: tl.constexpr,
                HEADS: tl.constexpr,
                SS: tl.constexpr,
                SB: tl.constexpr,
                SH: tl.constexpr,
                BLOCK: tl.constexpr,
                INTERPRETER: tl.constexpr = False):
    # Omni has 16384 tokens, all row blocks are full.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 128)
    token, head = row // HEADS, row % HEADS
    if HEADS == 32:
        offset = (head // 8) * 1280 + (head % 8) * 128
    else:
        offset = head * 1280 + 1024
    dst = (token * 5120 + offset)[:, None] + col[None, :]
    src = ((token // BATCH) * SS + (token % BATCH) * SB + head * SH)
    half = tl.arange(0, 64)
    table = token[:, None] * 128 + half[None, :]
    base = src[:, None] + half[None, :]
    a, b = _paired_results(
        tl.load(grad + base).to(tl.float32),
        tl.load(grad + base + 64).to(tl.float32),
        tl.load(cos + table).to(tl.float32),
        tl.load(cos + table + 64).to(tl.float32),
        tl.load(sin + table).to(tl.float32),
        tl.load(sin + table + 64).to(tl.float32), True, INTERPRETER)
    dy = tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (BLOCK, 128)).to(tl.float32)
    inp = tl.load(x + row[:, None] * 128 + col[None, :]).to(tl.float32)
    w = tl.load(gamma + col).to(tl.float32)
    inv = tl.load(inv_rms + row).to(tl.float32)
    norm = inp * inv[:, None]
    scaled = dy * w[None, :]
    dot = tl.sum(norm * scaled, axis=1) * (1. / 128)
    dx = (scaled - norm * dot[:, None]) * inv[:, None]
    tl.store(packed_grad + dst, dx.to(tl.bfloat16, fp_downcast_rounding='rtne'))
    tl.store(partials + tl.program_id(0) * 128 + col, tl.sum(dy * norm, axis=0))


_seen = 0
_verified = 0


class PackedRotary(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, wq, wk, eps, c, s):
        # Run the original TE normalization. Save exactly the same compact
        # buffers and the paired coefficients for this autograd node.
        (q, k, v), saved = _project_qkv(x, wq, wk, eps)
        ctx.save_for_backward(*saved, c, s)
        return rotate_pairs(q, c, s, 2048), rotate_pairs(k, c, s, 2048), v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        global _seen, _verified
        q, k, wq, wk, iq, ik, c, s = ctx.saved_tensors
        if torch.is_grad_enabled():
            raise RuntimeError('Fused QK requires first-order gradients')
        dx = q.new_empty((8192, 2, 5120))
        check = VERIFY_WARMUP and _verified < 8
        if check:
            ref = torch.empty_like(dx)
            ref.view(8192, 2, 4, 1280)[..., 1152:].copy_(dv)
        dw = []
        for h, x, w, inv, g in ((32, q, wq, iq, dq), (4, k, wk, ik, dk)):
            rows = 16384 * h
            if g.shape != (8192, 2, h, 128) or g.dtype != torch.bfloat16 or x.shape != (rows, 128) or g.stride(-1) != 1:
                raise RuntimeError(f'Unexpected QK gradient {g.shape} {g.stride()}')
            p = x.new_empty((rows // 32, 128), dtype=torch.float32)
            _fused_norm[(p.size(0), )](
                x, w, inv, g, dx, p, c, s, 2, h, *g.stride()[:3], 32, num_warps=4, enable_fp_fusion=False)
            dw.append(p.sum(0).to(w.dtype))
            if check:
                rotated = rotate_pairs(g, c, s, 2048, backward=True)
                partial = torch.empty_like(p)
                _qk_grad[(p.size(0), )](
                    x, w, inv, rotated, ref, partial, rows, 2, h, *rotated.stride(), 32, enable_fp_fusion=False)
                if not torch.equal(partial.view(torch.int32), p.view(torch.int32)):
                    raise RuntimeError('Q/K weight-gradient partial mismatch')
                if not torch.equal(partial.sum(0).to(w.dtype).view(torch.int16), dw[-1].view(torch.int16)):
                    raise RuntimeError('Q/K weight gradient mismatch')
                del rotated, partial
        dx.view(8192, 2, 4, 1280)[..., 1152:].copy_(dv)
        if check:
            if not torch.equal(dx.view(torch.int16), ref.view(torch.int16)):
                raise RuntimeError('Packed QKV gradient mismatch')
            _verified += 1
            if _verified == 8:
                print(f"QWEN_FUSED_QK_PASS rank={os.environ['RANK']} checked=8", flush=True)
        _seen += 1
        return dx, *dw, None, None, None


def _angles(layer, args, kwargs):
    cfg = layer.config
    if (not layer.training or cfg.apply_rope_fusion or cfg.multi_latent_attention or cfg.rotary_interleaved
            or cfg.attention_scaling != 1. or (cfg.no_rope_freq and cfg.no_rope_freq[layer.layer_number - 1])
            or getattr(cfg, 'context_parallel_size', 1) != 1 or kwargs.get('inference_params') is not None):
        return None

    def arg(index, name):
        return args[index] if len(args) > index else kwargs.get(name)

    if any(
            arg(idx, name) is not None
            for idx, name in ((3, 'inference_context'), (5, 'rotary_pos_cos'), (6, 'rotary_pos_sin'),
                              (7, 'rotary_pos_cos_sin'), (9, 'packed_seq_params'))):
        return None
    freq = arg(4, 'rotary_pos_emb')
    if isinstance(freq, tuple):
        if len(freq) != 2 or freq[0] is not freq[1]:
            return None
        freq = freq[0]
    if (not isinstance(freq, torch.Tensor) or freq.requires_grad or freq.is_inference()
            or freq.shape != (8192, 2, 1, 128)):
        return None
    return freq


def install_rotary(cls, counts):
    # The pinned training path passes Q/K/V through the inference adjustment
    # unchanged. Drop only the rotary argument paired with these exact tensors.
    if any(os.environ.get(k) != '1'
           for k in ('QWEN_MROPE_BATCH_FIRST', 'QWEN_ATTENTION_BHSD',
                     'QWEN_MROPE_PAIRED')) or os.environ.get('QWEN_MROPE_PAIRED_BLOCK') != '2048':
        raise ValueError('Fused Q/K backward needs paired 2048 BHSD')
    atexit.register(
        lambda: print(f"QWEN_FUSED_QK rank={os.environ['RANK']} hits={_seen} verified={_verified}", flush=True))
    current = ContextVar('omni_packed_rotation', default=None)
    joint = os.environ.get('QWEN_JOINT_FA') == '1'
    if joint:
        from qwen_joint_fa import install
        install(current)
    forward = cls.forward
    adjust = cls._adjust_key_value_for_inference

    @wraps(forward)
    def attention(self, *args, **kwargs):
        freq = _angles(self, args, kwargs)
        state = [self, freq, None]
        token = current.set(state)
        try:
            outputs = forward(self, *args, **kwargs)
            if state[2] is not None:
                raise RuntimeError('Fused Q/K rotation was not consumed by attention')
            return outputs
        finally:
            current.reset(token)

    def project(self, packed):
        state = current.get()
        if state is None or state[0] is not self or state[1] is None or state[1].device != packed.device:
            return None
        if state[2] is not None:
            raise RuntimeError('Unexpected nested Q/K projection')
        freq = state[1]
        tables = getattr(freq, '_qwen_mrope_tables', None)
        if tables is None or tables[0] != freq._version:
            tables = (freq._version, coefficients(freq))
            freq._qwen_mrope_tables = tables
        qkv = PackedRotary.apply(packed, self.q_layernorm.weight, self.k_layernorm.weight, self.q_layernorm.eps,
                                 *tables[1])
        if joint and torch.is_grad_enabled() and qkv[0].grad_fn is not None:
            state.append((packed, self.q_layernorm.weight, self.k_layernorm.weight, qkv))
        state[2] = (qkv, tables[0])
        counts['packed_rotary'] += 1
        return qkv

    @wraps(adjust)
    def consume(self, *args, **kwargs):
        result = adjust(self, *args, **kwargs)
        state = current.get()
        if state is None or state[0] is not self or state[2] is None:
            return result
        q, k, v, angles, mask, table = result
        qkv, version = state[2]
        freq = state[1]
        if (any(t is not u for t, u in zip(qkv, (q, k, v))) or table is not None or not isinstance(angles, tuple)
                or len(angles) != 2 or angles[0] is not freq or angles[1] is not freq or freq._version != version):
            raise RuntimeError('Attention changed tensors or frequencies after fused Q/K rotation')
        state[2] = None
        counts['consumed'] += 1
        return q, k, v, None, mask, table

    cls.forward = attention
    cls._adjust_key_value_for_inference = consume
    return project
