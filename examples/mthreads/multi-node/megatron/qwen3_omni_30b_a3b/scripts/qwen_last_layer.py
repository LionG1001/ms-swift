"""Bounded compact EP4 final layer. Only the final block returns compact states."""
import os
import qwen_last_fa as fa
import qwen_last_plan as last_plan
import torch
from functools import wraps


def attention(original,
              query,
              key,
              value,
              attention_mask,
              *,
              attn_mask_type=None,
              attention_bias=None,
              packed_seq_params=None,
              **kwargs):
    plan = last_plan.active[1]
    if not plan.prefix or os.environ.get('QWEN_LAST_SPARSE_BWD') != '1':
        out = original(
            query,
            key,
            value,
            attention_mask,
            attn_mask_type=attn_mask_type,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            **kwargs)
        return fa.dense_output(out, plan)
    assert attention_bias is None and packed_seq_params is None
    if attn_mask_type.name != 'causal':
        raise RuntimeError('Sparse backward requires strictly causal self-attention')
    if fa.sparse[0] == 0:
        print(
            'LAST_ATTENTION',
            os.environ['RANK'],
            attn_mask_type,
            None if attention_mask is None else attention_mask.shape,
            flush=True)
    if attention_mask is not None:
        if attention_mask.dtype != torch.bool or attention_mask.shape[-2:] != (fa.S, fa.S):
            raise ValueError('Expected a boolean sequence-by-sequence mask')
        columns = torch.arange(fa.S, device=query.device)[None, :]
        matches = []
        for a, b in ((0, plan.prefix), (plan.suffix, fa.S)):
            causal = columns > torch.arange(a, b, device=query.device)[:, None]
            matches.append((attention_mask[..., a:b, :] == causal).all())
        if not (matches[0] & matches[1]).item():
            raise ValueError('Unexpected non-causal mask on a selected attention row')
    return fa.SparseFA.apply(query, key, value, plan)


def install():
    if not __debug__:
        raise RuntimeError('Last-block validation requires Python assertions')
    from mcore_bridge.model.modules.transformer_layer import TransformerLayer
    original = TransformerLayer.forward

    @wraps(original)
    def forward(self, *args, **kwargs):
        if self.layer_number != 48 or self.config.num_layers != 48:
            return original(self, *args, **kwargs)
        assert self.training and torch.is_grad_enabled() and self.is_moe_layer
        c = self.config
        assert not (c.hidden_dropout or c.attention_dropout or c.moe_aux_loss_coeff or c.moe_z_loss_coeff
                    or c.moe_expert_capacity_factor or c.moe_router_enable_expert_bias or c.mlp_padding_free
                    or c.fp32_residual_connection or c.mtp_num_layers or c.add_bias_linear)
        assert not self.self_attention.checkpoint_core_attention
        assert not args and kwargs['hidden_states'].shape == (8192, 2, 2048)
        assert kwargs.get('context') is None and kwargs.get('inference_context') is None
        plan = last_plan.begin()
        if not getattr(self, '_joint_installed', False):
            dispatcher = self.mlp.token_dispatcher
            parent = dispatcher._qwen_fanout
            assert parent.enabled and parent.route_ipc and parent.order is not None
            dispatcher._qwen_fanout = parent.small
            self._last_original_order = parent.order
            from functools import partial
            core = self.self_attention.core_attention
            core.forward = partial(attention, core.forward)
            bda = self.self_attn_bda

            def compact_bda(*opts, **kw):
                add = bda(*opts, **kw)

                def compute(attn, residual, prob):
                    assert attn[0].shape == (fa.N, 2, 2048) and not prob
                    return add(attn, last_plan.active[1].pick(residual), prob)

                return compute

            self.self_attn_bda = compact_bda
            self._joint_installed = True
            print(
                f"LAST_JOINT rank={os.environ['RANK']} layer=48 Q={fa.N} KV={fa.S} EP_rows={fa.N * 2} "
                f"prefix={plan.prefix} suffix={plan.suffix}",
                flush=True)
        arena = self.mlp.token_dispatcher._qwen_fanout
        arena.order = plan.pick(self._last_original_order.view(fa.S, 2)).flatten().contiguous()
        pad = kwargs.get('padding_mask')
        if pad is not None:
            assert pad.shape == (2, 8192)
            kwargs['padding_mask'] = plan.pick(pad.t()).t().contiguous()
        out, context = original(self, *args, **kwargs)
        assert out.shape == (fa.N, 2, 2048)
        return out, context

    TransformerLayer.forward = forward
