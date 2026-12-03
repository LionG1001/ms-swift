"""Use MATE packed GDN forward with the original FLA training backward."""

from collections import Counter
from functools import wraps

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_decay_similarity(UNGATED, PREFIX, CU, CHUNKS, GATED, H: tl.constexpr, C: tl.constexpr):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    sequence = tl.load(CHUNKS + 2 * chunk)
    chunk_number = tl.load(CHUNKS + 2 * chunk + 1)
    start = tl.load(CU + sequence) + chunk_number * C
    end = tl.load(CU + sequence + 1)
    lane = tl.arange(0, C)
    token = start + lane
    prefix = tl.load(PREFIX + token * H + head, token < end, 0).to(tl.float32)
    valid_row = token[:, None] < end
    causal = (lane[:, None] >= lane[None, :]) & valid_row
    matrix = (token[:, None] * H + head) * C + lane[None, :]
    value = tl.load(UNGATED + matrix, causal, 0).to(tl.float32)
    # FLA's gated inverse is D A D^-1, with D from the forget-gate prefix and A from MATE.
    ratio = tl.exp2(tl.minimum(prefix[:, None] - prefix[None, :], 0.0))
    tl.store(GATED + matrix, value * ratio, valid_row)


def enable_packed_mate_gdn_prefill(*, save_training_state=False):
    import fla.ops.gated_delta_rule.chunk as gdn
    from mate.gdn_kernels.tilelang.gdn_kkt_solve import kkt_solve
    from mate.gdn_kernels.tilelang.gdn_prefill import fused_chunk_gdn_prefill

    original = gdn.chunk_gated_delta_rule_fwd
    counts = Counter()
    restore_state = None
    if save_training_state:
        from megatron_fla_mate_state import enable_mate_training_state

        prefill, restore_state = enable_mate_training_state(gdn, fused_chunk_gdn_prefill, counts)
    else:
        def prefill(*, chunk_indices, **kwargs):
            return fused_chunk_gdn_prefill(**kwargs)

    @wraps(original)
    def forward(
        q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first=False,
        cu_seqlens=None, cp_context=None, chunk_indices=None, use_gate_in_kernel=False,
        A_log=None, dt_bias=None, chunk_size=64,
    ):
        if (
            q.device.type != "musa" or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or q.shape != k.shape or k.shape != (1, 16384, 16, 128) or v.shape != (1, 16384, 32, 128)
            or chunk_size != 64 or state_v_first or output_final_state or use_gate_in_kernel
            or initial_state is not None or cp_context is not None or A_log is not None or dt_bias is not None
            or g is None or beta is None or g.shape != v.shape[:3] or beta.shape != g.shape
            or g.dtype != torch.float32 or not scale
            or beta.dtype not in (torch.bfloat16, torch.float32)
            or cu_seqlens is None or cu_seqlens.ndim != 1 or cu_seqlens.numel() <= 2
            or chunk_indices is None or chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2
            or any(t.dtype not in (torch.int32, torch.int64) for t in (cu_seqlens, chunk_indices))
            or not all(t.is_contiguous() and t.device == q.device
                       for t in (q, k, v, g, beta, cu_seqlens, chunk_indices))
        ):
            counts["fallback"] += 1
            return original(
                q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first,
                cu_seqlens, cp_context, chunk_indices, use_gate_in_kernel, A_log, dt_bias, chunk_size,
            )

        beta_fp32 = beta.float()
        ungated = kkt_solve(k=k, b=beta_fp32, cu_seqlens=cu_seqlens)
        output, _, final_state = prefill(
            q=q, k=k, v=v, a=ungated, g=g, b=beta_fp32, scale=scale,
            output_final_state=False, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        )
        prefix = gdn.chunk_local_cumsum(
            g, chunk_size=chunk_size, scale=gdn.RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        )
        gated = torch.empty_like(ungated)
        _apply_decay_similarity[(chunk_indices.shape[0], v.shape[2])](
            ungated, prefix, cu_seqlens, chunk_indices, gated, H=v.shape[2], C=chunk_size,
        )
        counts["mate_forward"] += 1
        return prefix, output, gated, final_state, initial_state, None

    gdn.chunk_gated_delta_rule_fwd = forward

    def restore():
        gdn.chunk_gated_delta_rule_fwd = original
        if restore_state is not None:
            restore_state()

    return counts, restore
