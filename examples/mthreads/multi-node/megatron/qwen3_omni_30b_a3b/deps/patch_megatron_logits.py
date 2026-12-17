"""Project lm_head only on tokens that carry loss.

A full fp32 logit tensor for two 9216 sequences is 2 * 9216 * 152064 * 4
bytes, about 10.44 GiB. Masked positions have zero logit gradient, so the
language-model loss and the decoder gradients stay the same when those
positions are left out of the vocabulary GEMM.
"""
from __future__ import annotations

import atexit
import logging
import os
from collections import Counter
from functools import wraps

_log = logging.getLogger('patch_megatron_logits')
_logged = False
_orig = None
_positions_attr = '_qwen_supervised_positions'
_counts = None


def _batch_with_cpu_positions(original):

    @wraps(original)
    def prepare(args, data, vp_stage=None):
        prior_labels = data.get('labels')
        batch = original(args, data, vp_stage=vp_stage)
        labels = batch.get('labels')
        # Swift shifts the CPU labels in data before creating its device batch.
        cpu_labels = data.get('labels')
        if (args.task_type == 'causal_lm' and args.tensor_model_parallel_size == args.context_parallel_size == 1
                and not args.padding_free and labels is not None and cpu_labels is not None
                and cpu_labels is not prior_labels and cpu_labels.device.type == 'cpu' and cpu_labels.ndim == 2
                and cpu_labels.shape == labels.shape):
            positions = cpu_labels.transpose(0, 1).reshape(-1).ne(-100).nonzero(as_tuple=False).flatten()
            if os.environ.get('QWEN_LAST_COMPACT') == '1' and int(os.environ['RANK']) >= 8:
                import qwen_last_plan as last_plan
                last_plan.enqueue(labels, positions)
            setattr(labels, _positions_attr, positions.to(labels.device, non_blocking=True))
        return batch

    return prepare


def _postprocess(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs):
    global _logged
    if (not self.training or labels is None or hidden_states is None or hidden_states.dim() != 3 or labels.dim() != 2
            or getattr(self, 'mtp_process', False)):
        return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)

    seq, batch, _ = hidden_states.shape
    compact = os.environ.get('QWEN_LAST_COMPACT') == '1' and seq == 1024 and batch == 2
    if compact:
        assert self.post_process and labels.shape == (2, 8192) and getattr(labels, _positions_attr, None) is not None
        seq = 8192
    if labels.shape != (batch, seq):
        return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)

    # hidden is [s, b, h]; labels are [b, s]. Flatten in [s, b] order.
    index = getattr(labels, _positions_attr, None)
    if index is None:
        keep = labels.ne(-100)
        if not bool(keep.any()) or bool(keep.all()):
            return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)
        index = keep.transpose(0, 1).reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        kind = 'device'
    else:
        if index.numel() in (0, seq * batch):
            return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)
        kind = 'cpu'
    if _counts is not None:
        _counts[kind] += 1
    if compact:
        import qwen_last_plan as last_plan
        mapped = last_plan.end(labels).mapped
        sliced_h = hidden_states.flatten(0, 1).index_select(0, mapped)
    else:
        sliced_h = hidden_states.reshape(seq * batch, -1).index_select(0, index)
    n = index.numel()
    sliced_h = sliced_h.view(n, 1, -1)
    sliced_labels = labels.transpose(0, 1).reshape(-1).index_select(0, index).view(1, n)
    if not _logged:
        _logged = True
        _log.info('lm_head positions=%s of seq=%s batch=%s', n, seq, batch)
    loss_small = _orig(self, sliced_h, input_ids, position_ids, sliced_labels, *args, **kwargs)
    full = loss_small.new_zeros(batch, seq)
    full[index % batch, index // batch] = loss_small.view(-1)
    return full


def install() -> None:
    global _orig, _counts
    from mcore_bridge.model.gpt_model import GPTModel

    _orig = GPTModel._postprocess
    GPTModel._postprocess = _postprocess
    if os.environ.get('QWEN_LM_HEAD_CPU_POSITIONS') == '1':
        from swift.megatron.trainers import utils

        _counts = Counter()
        utils.get_batch_on_this_pp_rank = _batch_with_cpu_positions(utils.get_batch_on_this_pp_rank)
        atexit.register(lambda: print(
            f"QWEN_LM_HEAD_CPU_POSITIONS rank={os.environ.get('RANK', '?')} counts={dict(_counts)}",
            flush=True,
        ))
