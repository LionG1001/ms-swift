"""Validate MATE row counts in the same physical order as the expert weights."""
import torch
from qwen_runtime import VERIFY_WARMUP


def device_counts(split_cache, rows, x, counts):
    if split_cache is not None:
        splits = split_cache.get(rows, x.device)
        if VERIFY_WARMUP and counts['split_check'] < 16:
            reference = torch.tensor(rows, dtype=torch.int32, device=x.device)
            if not torch.equal(splits, reference):
                raise RuntimeError('Cached row vector differs from the physical expert splits')
            counts['split_check'] += 1
        counts['split_lookup'] += 1
    else:
        splits = torch.tensor(rows, dtype=torch.int32, device=x.device)
    return splits
