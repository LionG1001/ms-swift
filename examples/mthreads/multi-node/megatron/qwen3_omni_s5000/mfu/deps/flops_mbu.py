"""Analytic FLOPs and traffic model for the Qwen3-Omni Thinker SFT fixture."""

import math
import os
from dataclasses import dataclass

DTYPE_BYTES = 2
PEAK_TFLOPS_DATASHEET = 460.0
PEAK_BANDWIDTH_GBPS = 1600.0


@dataclass(frozen=True)
class OmniShape:
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    num_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 768
    query_width: int = 4096
    kv_width: int = 512
    vocab_size: int = 152064
    audio_width: int = 1280
    audio_ffn: int = 5120
    audio_layers: int = 32
    audio_channels: int = 480


def _decoder_weights(shape, experts):
    h = shape.hidden_size
    attention = 2 * h * (shape.query_width + shape.kv_width)
    router = h * shape.num_experts
    mlp = experts * 3 * h * shape.moe_intermediate_size
    return shape.num_hidden_layers * (attention + router + mlp)


def _audio_weights(shape):
    d = shape.audio_width
    c = shape.audio_channels
    layers = shape.audio_layers * (4 * d * d + 2 * d * shape.audio_ffn)
    return 9 * (c + 2 * c * c) + 16 * c * d + layers + d * (d + shape.hidden_size)


def forward_flops(batch, seq, audio_frames, audio_tokens, shape):
    supervised = int(os.environ.get("S5000_SUPERVISED_TOKENS", seq))
    decoder = (
        2 * seq * _decoder_weights(shape, shape.num_experts_per_tok)
        + 4 * shape.num_hidden_layers * shape.query_width * (seq * (seq + 1) // 2)
        + 2 * supervised * shape.hidden_size * shape.vocab_size
    )
    chunks = math.ceil(audio_frames / 100)
    c = shape.audio_channels
    d = shape.audio_width
    conv = 18 * chunks * (50 * 64 * c + (25 * 32 + 13 * 16) * c * c)
    conv_projection = 2 * chunks * 13 * 16 * c * d
    windows, tail = divmod(audio_tokens, 104)
    encoder = shape.audio_layers * (
        2 * audio_tokens * (4 * d * d + 2 * d * shape.audio_ffn)
        + 4 * (windows * 104**2 + tail**2) * d
    )
    audio_projection = 2 * audio_tokens * d * (d + shape.hidden_size)
    return batch * (decoder + conv + conv_projection + encoder + audio_projection)


def llm_weight_bytes(shape):
    return DTYPE_BYTES * (
        _decoder_weights(shape, shape.num_experts)
        + 2 * shape.hidden_size * shape.vocab_size
    )


def audio_weight_bytes(shape):
    return DTYPE_BYTES * _audio_weights(shape)


def llm_activation_bytes(batch, seq, shape):
    h, e, k = shape.hidden_size, shape.moe_intermediate_size, shape.num_experts_per_tok
    per_layer = 10 * h + 2 * shape.query_width + 4 * shape.kv_width + k * (3 * h + 5 * e)
    return DTYPE_BYTES * batch * seq * per_layer * shape.num_hidden_layers


def audio_activation_bytes(audio_frames, audio_tokens, shape):
    c, d = shape.audio_channels, shape.audio_width
    conv = math.ceil(audio_frames / 100) * c * (50 * 64 + 25 * 32 + 13 * 16)
    layers = audio_tokens * shape.audio_layers * (10 * d + 3 * shape.audio_ffn)
    return DTYPE_BYTES * (conv + layers)


def compulsory_bytes(batch, seq, audio_frames, audio_tokens, shape, *, train_audio):
    audio_passes = 2 if train_audio else 1
    return (
        2 * llm_weight_bytes(shape)
        + audio_passes * audio_weight_bytes(shape)
        + 2 * llm_activation_bytes(batch, seq, shape)
        + audio_passes * audio_activation_bytes(audio_frames, audio_tokens, shape)
    )


def mfu_pct(forward, step_s, peak_tflops):
    return 300 * forward / (step_s * peak_tflops * 1e12)


def mbu_pct(traffic, step_s, peak_bw):
    return 100 * traffic / (step_s * peak_bw * 1e9)
