"""Preallocate the same bounded ACE token capacity on every expert rank."""


def set_ace_token_capacity(capacity):
    import importlib
    from megatron.core.transformer.moe import fused_a2a as core

    if capacity <= 0:
        raise ValueError("ACE token capacity must be positive")
    if core._buffer is not None:
        raise RuntimeError("ACE capacity must be configured before constructing its buffer")
    adapter = importlib.import_module("musa_patch.deepep_ace.fused_a2a")
    previous = adapter._buffer_ace_token_capacity
    if previous > capacity:
        raise ValueError("Do not shrink an existing ACE token capacity")
    adapter._buffer_ace_token_capacity = capacity
    core._buffer_ace_token_capacity = capacity
    return {"token_capacity": capacity, "previous_capacity": previous}
