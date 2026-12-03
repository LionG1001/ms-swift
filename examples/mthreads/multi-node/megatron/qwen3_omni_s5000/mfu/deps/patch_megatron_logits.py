"""Project lm_head only on tokens that carry loss.

A full fp32 logit tensor for two 9216 sequences is 2 * 9216 * 152064 * 4
bytes, about 10.44 GiB. Masked positions have zero logit gradient, so the
language-model loss and the decoder gradients stay the same when those
positions are left out of the vocabulary GEMM.
"""
from __future__ import annotations

import logging

_log = logging.getLogger("patch_megatron_logits")
_logged = False
_orig = None


def _postprocess(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs):
    global _logged
    if (
        not self.training
        or labels is None
        or hidden_states is None
        or hidden_states.dim() != 3
        or labels.dim() != 2
        or getattr(self, "mtp_process", False)
    ):
        return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)

    seq, batch, _ = hidden_states.shape
    if labels.shape != (batch, seq):
        return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)

    keep = labels.ne(-100)
    if not bool(keep.any()) or bool(keep.all()):
        return _orig(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)

    # hidden is [s, b, h]; labels are [b, s]. Flatten in [s, b] order.
    keep_sb = keep.transpose(0, 1).reshape(-1)
    index = keep_sb.nonzero(as_tuple=False).squeeze(-1)
    sliced_h = hidden_states.reshape(seq * batch, -1).index_select(0, index)
    n = index.numel()
    sliced_h = sliced_h.view(n, 1, -1)
    sliced_labels = labels.transpose(0, 1).reshape(-1).index_select(0, index).view(1, n)
    if not _logged:
        _logged = True
        _log.info("lm_head positions=%s of seq=%s batch=%s", n, seq, batch)
    loss_small = _orig(self, sliced_h, input_ids, position_ids, sliced_labels, *args, **kwargs)
    full = loss_small.new_zeros(batch, seq)
    full[index % batch, index // batch] = loss_small.view(-1)
    return full


def install() -> None:
    global _orig
    from mcore_bridge.model.gpt_model import GPTModel

    _orig = GPTModel._postprocess
    GPTModel._postprocess = _postprocess
