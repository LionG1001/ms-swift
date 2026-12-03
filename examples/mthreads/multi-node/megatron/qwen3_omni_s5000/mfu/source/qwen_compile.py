"""torch.compile the TransformerLayer forward on one pipeline stage (QWEN_TORCH_COMPILE=1).

Megatron 0.19.1 / swift expose no compile switch, but the image's inductor works on
MUSA (TE/torchada already emit triton_poi_fused_* kernels). The stage-1 trace shows
~250 small kernels per layer per micro-batch (norms, residual adds, casts, router
glue) behind a ~10 ms launch floor; compiling the layer lets inductor fuse those
chains. Only the chosen stage is compiled (QWEN_COMPILE_STAGE, default 1 = last):
stage 0 sits at ~79 GB of device memory and the inductor autotune needs headroom.
Graph breaks are expected at the tokens_per_expert D2H sync and the MCCL calls.
After QWEN_COMPILE_REPORT calls (default 64 = two micro-batches on a 30-layer stage)
the dynamo counters are printed so an eager fallback is visible in the log.
"""

import os

import torch

_state = {"n": 0, "reported": False}


def install_audio():
    """QWEN_COMPILE_AUDIO=1: torch.compile the HuggingFace audio encoder forward.

    The audio tower on the first pipeline stage issues ~4000 tiny kernels per micro-batch
    (conv frontend + 32 layers, under gradient checkpointing so forward and the backward
    recompute both pay it); the CPU launch path leaves the GPU idle for ~0.3 s per
    micro-batch while the tower's own GPU work is ~0.1 s. Inductor fuses the pointwise
    chains; the checkpoint wrapper calls the compiled function in both passes."""
    if os.environ.get("QWEN_COMPILE_AUDIO", "0") != "1":
        return
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    mode = os.environ.get("QWEN_COMPILE_MODE", "default")
    Qwen3OmniMoeAudioEncoder.forward = torch.compile(Qwen3OmniMoeAudioEncoder.forward, dynamic=False, mode=mode)
    print(f"QWEN_COMPILE_AUDIO active (rank {os.environ.get('RANK', '0')}): audio encoder forward compiled, mode={mode}", flush=True)


def install():
    install_audio()
    if os.environ.get("QWEN_TORCH_COMPILE", "0") != "1":
        return
    rank = int(os.environ.get("RANK", "0"))
    ranks_per_node = int(os.environ.get("QWEN_RANKS_PER_NODE", os.environ.get("NPROC_PER_NODE", "8")))
    stage = rank // max(ranks_per_node, 1)
    if stage != int(os.environ.get("QWEN_COMPILE_STAGE", "1")):
        return
    from megatron.core.transformer import transformer_block as _tb

    mode = os.environ.get("QWEN_COMPILE_MODE", "default")
    report_at = int(os.environ.get("QWEN_COMPILE_REPORT", "64"))
    original_init = _tb.TransformerBlock.__init__

    # The decoder layer is a TransformerLayer subclass with its own forward, so the
    # compiled version has to be bound per instance (instance attribute wins over the class).
    def block_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for layer in self.layers:
            compiled = torch.compile(layer.forward.__func__, dynamic=False, mode=mode)

            def forward(*args, _compiled=compiled, _layer=layer, **kwargs):
                # instance attribute: nn.Module.__call__ invokes it without binding self
                _state["n"] += 1
                if _state["n"] == report_at and not _state["reported"]:
                    _state["reported"] = True
                    try:
                        from torch._dynamo.utils import counters

                        stats = dict(counters["stats"])
                        breaks = dict(counters.get("graph_break", {})) if hasattr(counters, "get") else {}
                        print(f"QWEN_COMPILE report rank {rank} after {report_at} calls: stats={stats} "
                              f"n_breaks={len(breaks)} breaks={dict(list(breaks.items())[:10])}", flush=True)
                    except Exception as exc:  # pragma: no cover
                        print(f"QWEN_COMPILE report failed: {exc!r}", flush=True)
                return _compiled(_layer, *args, **kwargs)

            layer.forward = forward

    _tb.TransformerBlock.__init__ = block_init
    print(f"QWEN_TORCH_COMPILE active on stage {stage} (rank {rank}), mode={mode}", flush=True)
