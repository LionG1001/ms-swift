"""Select and record the Transformers FLA GDN paths for a benchmark."""

from collections import Counter
from functools import wraps
from inspect import getclosurevars


def require_fla_gdn(emit):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    gdn = modeling_qwen3_5_moe.torch_chunk_gated_delta_rule
    binding = gdn
    while (
        getclosurevars(binding).nonlocals.get("implementation") is not chunk_gated_delta_rule
        and hasattr(binding, "__wrapped__")
    ):
        binding = binding.__wrapped__
    if getclosurevars(binding).nonlocals.get("implementation") is not chunk_gated_delta_rule:
        raise RuntimeError("Transformers did not select the installed FLA GDN implementation.")

    @wraps(gdn)
    def record_fla_call(*args, **kwargs):
        output = gdn(*args, **kwargs)
        restore_gdn()
        emit({"event": "gdn_backend", "module": chunk_gated_delta_rule.__module__})
        return output

    def restore_gdn():
        modeling_qwen3_5_moe.torch_chunk_gated_delta_rule = gdn

    modeling_qwen3_5_moe.torch_chunk_gated_delta_rule = record_fla_call
    return restore_gdn


def enable_fla_gated_rmsnorm(emit):
    import torch
    from fla.modules.fused_norm_gate import rms_norm_gated
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNormGated

    original = Qwen3_5MoeRMSNormGated.forward
    recorded = False

    @wraps(original)
    def forward(module, hidden_states, gate=None):
        nonlocal recorded
        weight = module.weight
        if (
            gate is None
            or hidden_states.device.type != "musa"
            or hidden_states.dtype != torch.bfloat16
            or gate.shape != hidden_states.shape
            or gate.dtype != hidden_states.dtype
            or gate.device != hidden_states.device
            or weight.device != hidden_states.device
            or weight.dtype != hidden_states.dtype
            or weight.shape != (128,)
            or hidden_states.shape[-1] != 128
            or module.activation != "silu"
        ):
            return original(module, hidden_states, gate)

        output = rms_norm_gated(
            hidden_states, gate, weight, None, activation=module.activation, eps=module.variance_epsilon
        )
        if not recorded:
            emit({"event": "fla_gated_rmsnorm", "module": rms_norm_gated.__module__})
            recorded = True
        return output

    Qwen3_5MoeRMSNormGated.forward = forward

    def restore():
        Qwen3_5MoeRMSNormGated.forward = original

    return restore


def enable_fla_short_convolution():
    import torch
    from fla.modules.conv.causal_conv1d import causal_conv1d
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    native = modeling_qwen3_5_moe.causal_conv1d_fn
    counts = Counter()

    @wraps(native)
    def run(hidden_states, weight, bias=None, activation=None, **kwargs):
        if (
            hidden_states.ndim != 3 or hidden_states.shape[1] != 8192 or weight.shape != (8192, 4)
            or hidden_states.device.type != "musa" or hidden_states.dtype != torch.bfloat16
            or weight.device != hidden_states.device or weight.dtype != hidden_states.dtype
            or bias is not None or activation not in (None, "silu", "swish")
            or any(kwargs.get(name) is not None for name in ("seq_idx", "cu_seqlens", "cu_seq_lens_q"))
        ):
            counts["native"] += 1
            return native(hidden_states, weight, bias, activation, **kwargs)
        layout = hidden_states.transpose(1, 2)
        if not layout.is_contiguous():
            counts["native"] += 1
            return native(hidden_states, weight, bias, activation, **kwargs)
        result, _ = causal_conv1d(layout, weight=weight, activation=activation, backend="triton")
        counts["fla"] += 1
        return result.transpose(1, 2)

    modeling_qwen3_5_moe.causal_conv1d_fn = run
    return counts


def enable_fla_grouped_gdn(
    *, fuse_decay=False, packed=False, packed_chunk_size=64, packed_state_v_first=False, emit=None,
    tilelang_modules=(), tilelang_split_batch8=False
):
    """Pass grouped Q/K to FLA without duplicating heads. Preserve packed segment boundaries."""
    import torch
    from torch.nn.functional import softplus
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as model

    if packed_chunk_size not in (16, 32, 64):
        raise ValueError("Packed GDN chunk size must be 16, 32, or 64.")
    alternate_packed_layout = packed_chunk_size != 64 or packed_state_v_first
    if alternate_packed_layout and not packed:
        raise ValueError("A packed GDN layout requires the packed grouped path.")
    if fuse_decay or alternate_packed_layout:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    if tilelang_modules:
        from fla.modules.l2norm import l2norm
        from torch_kernels.attention import gated_delta_net

    original = model.Qwen3_5MoeGatedDeltaNet.forward
    counts = Counter()

    @wraps(original)
    def forward(module, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        cu_seqlens = kwargs.get("cu_seq_lens_q")
        packed_input = (
            packed and kwargs.keys() == {"cu_seq_lens_q"}
            and attention_mask is None
            and hidden_states.shape == (1, 16384, 2048)
            and isinstance(cu_seqlens, torch.Tensor)
            and cu_seqlens.device == hidden_states.device
            and cu_seqlens.dtype in (torch.int32, torch.int64)
            and cu_seqlens.is_contiguous() and cu_seqlens.ndim == 1 and cu_seqlens.numel() >= 2
        )
        fixed_input = not kwargs and hidden_states.ndim == 3 and hidden_states.shape[1:] == (4096, 2048)
        if (
            not module.training or cache_params is not None or not (fixed_input or packed_input)
            or hidden_states.device.type != "musa" or hidden_states.dtype != torch.bfloat16
            or (module.num_k_heads, module.num_v_heads, module.head_k_dim, module.head_v_dim) != (16, 32, 128, 128)
        ):
            counts["native"] += 1
            return original(module, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

        hidden_states = model.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch, length, _ = hidden_states.shape
        mixed_qkv = module.in_proj_qkv(hidden_states).transpose(1, 2)
        gate = module.in_proj_z(hidden_states)
        beta_logit = module.in_proj_b(hidden_states)
        decay = module.in_proj_a(hidden_states)
        mixed_qkv = model.causal_conv1d_fn(
            mixed_qkv, module.conv1d.weight.squeeze(1), module.conv1d.bias, activation=module.activation, **kwargs,
        ).transpose(1, 2)
        q, k, v = (
            tensor.reshape(batch, length, -1, module.head_k_dim)
            for tensor in mixed_qkv.split((module.key_dim, module.key_dim, module.value_dim), dim=-1)
        )
        fused_decay = (
            fuse_decay and (batch == 4 or packed_input) and decay.dtype == torch.bfloat16 and decay.is_contiguous()
            and module.A_log.shape == module.dt_bias.shape == (32,)
            and module.A_log.dtype == module.dt_bias.dtype == decay.dtype
            and module.A_log.device == module.dt_bias.device == decay.device
            and module.A_log.is_contiguous() and module.dt_bias.is_contiguous()
        )
        split_batch = tilelang_split_batch8 and batch == 8
        if fixed_input and module in tilelang_modules and (batch == 4 or split_batch):
            decay = -module.A_log.float().exp() * softplus(decay.float() + module.dt_bias)
            beta = beta_logit.sigmoid()
            if split_batch:
                outputs = []
                for start in range(0, batch, 4):
                    samples = slice(start, start + 4)
                    output, _ = gated_delta_net(
                        l2norm(q[samples]), l2norm(k[samples]), v[samples], decay[samples], beta[samples],
                        backend="tilelang",
                    )
                    outputs.append(output)
                output = torch.cat(outputs, dim=0)
                counts["tilelang_split_batch8"] += 1
            else:
                output, _ = gated_delta_net(l2norm(q), l2norm(k), v, decay, beta, backend="tilelang")
            counts["tilelang"] += 1
        else:
            use_direct_fla = fused_decay or (packed_input and alternate_packed_layout)
            delta_rule = chunk_gated_delta_rule if use_direct_fla else model.torch_chunk_gated_delta_rule
            extra = {}
            if fused_decay:
                # The Transformers hub adapter filters extra FLA keywords.
                extra.update(use_gate_in_kernel=True, A_log=module.A_log, dt_bias=module.dt_bias)
            else:
                decay = -module.A_log.float().exp() * softplus(decay.float() + module.dt_bias)
            if packed_input and alternate_packed_layout:
                extra.update(chunk_size=packed_chunk_size, state_v_first=packed_state_v_first)
            output, _ = delta_rule(
                q, k, v, g=decay, beta=beta_logit.sigmoid(), initial_state=None,
                output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens, **extra,
            )
        output = module.norm(output.reshape(-1, module.head_v_dim), gate.reshape(-1, module.head_v_dim))
        result = module.out_proj(output.reshape(batch, length, -1))
        counts["grouped_packed" if packed_input else "grouped"] += 1
        if fuse_decay:
            counts["fused_decay" if fused_decay else "eager_decay"] += 1
            if fused_decay and counts["fused_decay"] == 1 and emit is not None:
                emit({"event": "gdn_backend", "module": chunk_gated_delta_rule.__module__, "path": "direct_fused_decay"})
        return result

    model.Qwen3_5MoeGatedDeltaNet.forward = forward
    return counts


def diagnose_fla_packed_qk_grouping(emit, *, require_swift_grouping=False):
    """Check packed FLA Q/K heads, optionally grouping an existing adjacent repeat."""
    import torch
    from fla.ops.gated_delta_rule.chunk import ChunkGatedDeltaRuleFunction

    original = ChunkGatedDeltaRuleFunction.apply
    counts = Counter()

    def apply(cls, q, k, v, *args):
        cu_seqlens = args[6] if len(args) > 6 else None
        if (
            q.device.type != "musa" or q.dtype != torch.bfloat16
            or v.shape != (1, 16384, 32, 128) or cu_seqlens is None
        ):
            counts["native"] += 1
            return original(q, k, v, *args)
        if q.shape == k.shape == (1, 16384, 16, 128):
            counts["already_grouped"] += 1
            if counts["already_grouped"] == 1:
                emit({"event": "fla_packed_qk_diagnostic", "original_qk_heads": 16})
            return original(q, k, v, *args)
        if q.shape != v.shape or k.shape != v.shape:
            raise ValueError("Unexpected 16K GDN head geometry in the trained path.")
        if require_swift_grouping:
            raise RuntimeError("The experimental Swift packed path still duplicates Q/K heads.")
        if not counts["grouped_from_repeat"]:
            if not all(torch.equal(t[:, :, ::2, :], t[:, :, 1::2, :]) for t in (q, k)):
                raise RuntimeError("The original Q/K inputs are not repeated in adjacent pairs.")
            emit({"event": "fla_packed_qk_diagnostic", "original_qk_heads": 32})
        counts["grouped_from_repeat"] += 1
        return original(q[:, :, ::2, :].contiguous(), k[:, :, ::2, :].contiguous(), v, *args)

    ChunkGatedDeltaRuleFunction.apply = classmethod(apply)
    return counts


def enable_fla_separate_kkt(*, packed=False):
    """Use the two-stage Gram/solve for fixed 4K or an opt-in THD 16K layout."""
    import torch
    import fla.ops.gated_delta_rule.chunk as gdn
    from fla.ops.gated_delta_rule.chunk_fwd import (
        chunk_scaled_dot_kkt_fwd,
        recompute_w_u_fwd,
        solve_tril,
    )

    original = gdn.chunk_gated_delta_rule_fwd_intra
    counts = Counter()

    @wraps(original)
    def forward(k, v, g=None, beta=None, cu_seqlens=None, chunk_size=64, chunk_indices=None):
        if (
            chunk_size not in (16, 32, 64) or k.device.type != "musa" or k.dtype != torch.bfloat16
            or k.ndim != 4 or k.shape[2] not in (16, 32) or k.shape[3] != 128
            or v.shape != (*k.shape[:2], 32, 128)
            or v.device != k.device or v.dtype != k.dtype
            or g is None or beta is None or g.shape != v.shape[:3] or beta.shape != g.shape
            or g.device != k.device or beta.device != k.device
            or g.dtype != torch.float32 or beta.dtype not in (torch.bfloat16, torch.float32)
            or not all(tensor.is_contiguous() for tensor in (k, v, g, beta))
        ):
            counts["native"] += 1
            return original(k, v, g, beta, cu_seqlens, chunk_size, chunk_indices)

        fixed_4k = (
            chunk_size == 64 and k.shape[1] == 4096 and cu_seqlens is None and chunk_indices is None
        )
        packed_16k = (
            packed and k.shape[:2] == (1, 16384)
            and cu_seqlens is not None and cu_seqlens.ndim == 1 and cu_seqlens.numel() >= 2
            and chunk_indices is not None and chunk_indices.ndim == 2 and chunk_indices.shape[1] == 2
            and all(tensor.device == k.device and tensor.is_contiguous()
                    and tensor.dtype in (torch.int32, torch.int64) for tensor in (cu_seqlens, chunk_indices))
        )
        if not (fixed_4k or packed_16k):
            counts["native"] += 1
            return original(k, v, g, beta, cu_seqlens, chunk_size, chunk_indices)

        # Use the metadata prepared by FLA's forward. Backward reuses the same chunk map.
        boundaries = {"cu_seqlens": cu_seqlens, "chunk_indices": chunk_indices} if packed_16k else {}
        a = solve_tril(
            A=chunk_scaled_dot_kkt_fwd(k=k, g=g, beta=beta, chunk_size=chunk_size, **boundaries),
            output_dtype=k.dtype, **boundaries,
        )
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=a, g=g, **boundaries)
        counts["separate"] += 1
        if packed_16k:
            counts["separate_packed"] += 1
        return w, u, a

    gdn.chunk_gated_delta_rule_fwd_intra = forward
    return counts
