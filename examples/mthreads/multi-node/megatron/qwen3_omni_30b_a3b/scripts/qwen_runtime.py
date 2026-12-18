"""Process-local settings for the two-node Omni recipe."""
import os
from functools import lru_cache

# The launcher checks the same recipe on both nodes before any collective.
VERIFY_WARMUP = os.environ.get('QWEN_VERIFY_WARMUP', '0') == '1'


@lru_cache(None)
def physical_mps(device):
    """Use MATE's physical MP count for both persistent FA and cyclic expert tiles."""
    from mate.jit.mubin.gemm import gemm_api

    count = gemm_api.get_physical_num_mps(device)
    if count not in (56, 60):
        raise RuntimeError(f'Expected 56 or 60 physical MPs, got {count}')
    print(f"QWEN_MPS rank={os.environ.get('RANK', '?')} device={device} mps={count}", flush=True)
    return count
