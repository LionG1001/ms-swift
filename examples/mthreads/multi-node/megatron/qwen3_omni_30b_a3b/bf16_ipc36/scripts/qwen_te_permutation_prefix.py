"""Build TE's expert row maps with one prefix scan of the block counts."""

import torch
import triton
import triton.language as tl
from collections import Counter
from functools import wraps


@triton.jit
def _apply_block_prefix(transposed, token_major, prefix, rows, experts, BLOCK_SIZE: tl.constexpr):
    expert = tl.program_id(0)
    block = tl.program_id(1)
    chunk = expert * tl.cdiv(rows, BLOCK_SIZE) + block
    row = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_prefix = tl.load(prefix + chunk - 1, mask=chunk > 0, other=0)
    within_block = tl.load(transposed + expert * rows + row, mask=row < rows, other=0)
    index = tl.where(within_block == 0, -1, within_block + block_prefix - 1)
    tl.store(transposed + expert * rows + row, index, mask=row < rows)
    tl.store(token_major + row * experts + expert, index, mask=row < rows)


def make_row_id_map_prefix(routing_map, rows, experts):
    from transformer_engine.pytorch.triton.permutation import _row_id_map_pass_1_kernel_musa

    block_size = 256
    grid = (experts, triton.cdiv(rows, block_size))
    options = {'dtype': torch.int64, 'device': routing_map.device}
    transposed = torch.empty((experts, rows), **options)
    token_major = torch.empty((rows, experts), **options)
    block_counts = torch.empty(grid, **options)
    _row_id_map_pass_1_kernel_musa[grid](
        routing_map,
        transposed,
        block_counts,
        rows,
        routing_map.stride(0),
        routing_map.stride(1),
        block_size,
    )
    prefix = block_counts.view(-1).cumsum(dim=0)
    _apply_block_prefix[grid](transposed, token_major, prefix, rows, experts, block_size)
    return transposed, token_major


def enable_te_permutation_prefix(*, verify_first_call=False):
    """Keep the MUSA two-map ABI used by TE's BF16 fused permutation."""
    from transformer_engine.pytorch.triton import permutation

    counts = Counter()
    original = getattr(permutation, 'make_row_id_map_musa', None)
    if original is None or not hasattr(permutation, '_row_id_map_pass_1_kernel_musa'):
        counts['unavailable'] = 1
        return counts

    @wraps(original)
    def make_row_id_map(routing_map, num_tokens, num_experts):
        if (
            routing_map.device.type == 'musa'
            and routing_map.dtype == torch.bool
            and routing_map.shape == (num_tokens, num_experts)
            and routing_map.is_contiguous()
            and num_experts in (32, 64)
            and 0 < num_tokens <= 262144
        ):
            result = make_row_id_map_prefix(routing_map, num_tokens, num_experts)
            if verify_first_call and not counts['prefix']:
                reference = original(routing_map, num_tokens, num_experts)
                if not all(torch.equal(a, b) for a, b in zip(result, reference, strict=True)):
                    raise RuntimeError('The TE prefix row maps disagree with the original kernel.')
                counts['verified'] += 1
            counts['prefix'] += 1
            return result
        counts['fallback'] += 1
        return original(routing_map, num_tokens, num_experts)

    permutation.make_row_id_map_musa = make_row_id_map
    return counts
