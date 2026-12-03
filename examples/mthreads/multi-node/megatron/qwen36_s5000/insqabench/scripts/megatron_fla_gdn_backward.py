"""Select S5000 launch tiles for packed grouped GDN backward."""

from collections import Counter

import torch


class _PackedGDNKernel:
    def __init__(self, original, name, counts, tiles, flags):
        from triton.runtime import JITFunction

        self.original = original
        self.kernel = original.fn.fn
        if not isinstance(self.kernel, JITFunction):
            raise RuntimeError(f"Unexpected FLA kernel wrapper for {name}.")
        self.name = name
        self.counts = counts
        self.tiles = tiles
        self.flags = flags

    def __getitem__(self, grid):
        def launch(**arguments):
            k = arguments["k"]
            packed = (
                k.device.type == "musa" and k.dtype == torch.bfloat16
                and k.shape == (1, 16384, 16, 128)
                and (arguments["H"], arguments["HV"], arguments["K"], arguments["V"], arguments["BT"])
                == (16, 32, 128, 128, 64)
                and arguments["cu_seqlens"] is not None and arguments["g"] is not None
                and all(arguments.get(key) is None for key in ("gk", "dht", "dh0"))
                and not arguments.get("STATE_V_FIRST", False)
            )
            if not packed:
                self.counts[f"{self.name}_fallback"] += 1
                return self.original[grid](**arguments)

            arguments.update(self.tiles)
            result = self.kernel[grid](**arguments, **self.flags)
            self.counts[self.name] += 1
            return result

        return launch


def enable_packed_gdn_backward_tuning():
    import fla.ops.common.chunk_delta_h as recurrence
    import fla.ops.gated_delta_rule.wy_fast as wy

    counts = Counter()
    specifications = [
        (recurrence, "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64", "dhu",
         {"BV": 64, "num_warps": 8, "num_stages": 1},
         {"USE_GK": False, "USE_INITIAL_STATE": False, "USE_FINAL_STATE_GRADIENT": False}),
        (wy, "prepare_wy_repr_bwd_kernel", "wy",
         {"BK": 128, "BV": 128, "num_warps": 8, "num_stages": 2}, {}),
    ]
    installed = []
    for owner, attribute, key, tiles, flags in specifications:
        original = getattr(owner, attribute)
        adapter = _PackedGDNKernel(original, key, counts, tiles, {"USE_G": True, "IS_VARLEN": True, **flags})
        installed.append((owner, attribute, original, adapter))
    for owner, attribute, _, adapter in installed:
        setattr(owner, attribute, adapter)

    def restore():
        for owner, attribute, original, _ in installed:
            setattr(owner, attribute, original)

    return counts, restore
