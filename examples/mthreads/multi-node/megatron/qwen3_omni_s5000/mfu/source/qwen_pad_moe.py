"""Capacity-padded MoE dispatch: TE keeps its fast grouped GEMM, the host sync goes away.

The per-layer stall is `counts = local_map.sum(0).cpu()` (measured 12.2 ms, 1152/1920 calls per
step): TE's `_GroupedLinear` needs `m_splits` as *host* integers (it does torch.split and passes the
list to general_grouped_gemm), and any correct count needs the GPU.

Instead of waiting, the experts run on a capacity-padded layout whose per-expert sizes are known on
the host from the previous call:
  * expert e owns a contiguous block of `cap[e]` rows, `cap[e] = round_up(ceil(prev_count[e]*1.05)
    + 32, 128)`, so `m_splits = caps` is a static CPU list and TE splits, runs and accumulates
    gradients at full speed with no host sync in the steady state;
  * the padded permutation is built from device-side torch ops only: a per-expert cumsum gives each
    (token, expert) pair its row, an inverse scatter gives row -> token and row -> probability, and
    padding rows get probability 0 so they never reach the combine;
  * the current call's counts are read back asynchronously and only used on the next call; the first
    call of each layer does one exact read (48 host reads for the whole run).
Cost: (sum caps / real pairs) - 1 extra GEMM work, about 5%; gain: the whole 12.2 ms sync.

Enable with QWEN_PAD_MOE=1; the stock path is untouched when the flag is off.
"""
import os

import torch


_STATS = {}


def _round_up(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def _capacity_from(observed, growth=1.0, margin=8, multiple=8):
    return [max(_round_up(int(c * growth) + margin, multiple), multiple) for c in observed]


class PaddedDispatch:
    """Padded permutation/combine state for one MoE layer (one dispatcher instance)."""

    def __init__(self, num_experts, num_tokens, growth=1.0, margin=8, multiple=8):
        self.num_experts = num_experts
        self.num_tokens = num_tokens
        self.growth = growth
        self.margin = margin
        self.multiple = multiple
        self.caps = None
        self.pending = None
        self.aux = None

    def _refresh_caps(self):
        """Adopt the previous call's counts if the async copy has landed (never blocks)."""
        if self.pending is None:
            return
        buf, event = self.pending
        if not event.query():
            return
        observed = [int(v) for v in buf.tolist()]
        if not any(observed):
            return
        caps = _capacity_from(observed, self.growth, self.margin, self.multiple)
        if self.caps is None or any(c > old for c, old in zip(caps, self.caps)):
            self.caps = caps

    def _remember(self, counts):
        if self.pending is None:
            buf = torch.empty(self.num_experts, dtype=torch.int32, pin_memory=True)
        else:
            buf = self.pending[0]
        buf.copy_(counts, non_blocking=True)
        event = torch.musa.Event()
        event.record()
        self.pending = (buf, event)

    def build(self, local_map, probs, hidden):
        """Pad, permute and return (hidden_padded, probs_padded, caps_cpu, aux)."""
        dev = hidden.device
        counts = local_map.sum(dim=0, dtype=torch.int32)
        self._refresh_caps()
        exact_first = self.caps is None
        if exact_first:
            # First call of this layer for the whole run: use the exact sizes (one host read in
            # total, 48 for the run) so nothing can overflow before the capacities are known.
            observed = [int(v) for v in counts.cpu().tolist()]
            self.caps = _capacity_from(observed, self.growth, self.margin, self.multiple)
            caps = list(observed)

        caps = caps if exact_first else self.caps
        caps_dev = torch.tensor(caps, device=dev, dtype=torch.int64)
        offsets = torch.cumsum(caps_dev, 0) - caps_dev                    # [G] block starts
        total_rows = int(sum(caps))

        cum = local_map.to(torch.int32).cumsum(dim=0)                     # running per-expert count
        rank = (cum - 1).clamp(min=0)
        caps_dev_i = caps_dev.unsqueeze(0)
        fits = rank < caps_dev_i                                          # never exceed the block
        slots = offsets.unsqueeze(0) + rank.to(torch.int64)               # [T, E]
        trash = torch.full_like(slots, total_rows)
        flat_slot = torch.where(local_map & fits, slots, trash).reshape(-1)

        flat_token = torch.arange(self.num_tokens, device=dev, dtype=torch.int64)[:, None] \
            .expand_as(local_map).reshape(-1)

        token_of_row = torch.zeros(total_rows + 1, dtype=torch.int64, device=dev)
        token_of_row.scatter_(0, flat_slot, flat_token)
        row_hit = torch.zeros(total_rows + 1, dtype=torch.bool, device=dev)
        row_hit.scatter_(0, flat_slot, torch.ones_like(flat_slot, dtype=torch.bool))
        probs_to = torch.zeros(total_rows + 1, dtype=probs.dtype, device=dev)
        probs_to.scatter_(0, flat_slot, torch.where(local_map, probs, torch.zeros_like(probs)).reshape(-1))

        token_of_row = token_of_row[:total_rows]
        probs_row = torch.where(row_hit[:total_rows], probs_to[:total_rows],
                                torch.zeros((), dtype=probs.dtype, device=dev))

        hidden_padded = hidden.index_select(0, token_of_row)              # differentiable gather
        if os.environ.get("QWEN_PAD_MOE_MEMLOG", "0") == "1":
            _STATS["calls"] = _STATS.get("calls", 0) + 1
            if _STATS["calls"] % 400 == 0:
                print(f"QWEN_PAD_MOE mem: rows={total_rows} caps={int(sum(caps))} "
                      f"alloc={torch.musa.memory_allocated() / 2**30:.2f} GiB "
                      f"peak={torch.musa.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        self.aux = (token_of_row, probs_row)
        self._remember(counts)
        return hidden_padded, probs_row, torch.tensor(caps, dtype=torch.int32), self.aux

    def combine(self, expert_out, aux):
        token_of_row, probs_row = aux
        out = torch.zeros(self.num_tokens, expert_out.shape[-1],
                          dtype=expert_out.dtype, device=expert_out.device)
        out.index_add_(0, token_of_row, expert_out * probs_row.unsqueeze(-1))
        return out

    def padded_row_mask(self):
        token_of_row, probs_row = self.aux
        return probs_row != 0


def install():
    if os.environ.get("QWEN_PAD_MOE", "0") != "1":
        return
    from megatron.core.transformer.moe import token_dispatcher

    dispatcher = token_dispatcher.MoEAllGatherTokenDispatcher
    reported = []

    def dispatch_postprocess(self, hidden_states, probs):
        slice_ = slice(self.local_expert_indices[0], self.local_expert_indices[-1] + 1)
        local_map = self.routing_map[:, slice_].contiguous()
        local_probs = probs[:, slice_].contiguous()
        state = self.__dict__.get("_pad_moe")
        if state is None:
            state = PaddedDispatch(local_map.shape[1], hidden_states.shape[0])
            self.__dict__["_pad_moe"] = state
        hidden_p, probs_p, caps, aux = state.build(local_map, local_probs, hidden_states)
        self.local_map = local_map
        self.local_probs = probs_p
        self._pad_aux = aux
        self.hidden_shape_before_permute = hidden_states.shape
        # combine_postprocess views the *pre-gather* local shape (the stock dispatcher records it
        # before the EP all-gather, which we replace). The reduce-scatter divides the token count by
        # ep_size, so rebuild that shape here.
        ep_size = int(getattr(self, "ep_size", 1) or 1)
        self.hidden_shape = (hidden_states.shape[0] // ep_size,) + tuple(hidden_states.shape[1:])
        if not reported and os.environ.get("RANK", "0") == "0":
            print(f"QWEN_PAD_MOE: capacity-padded experts, caps[:4]={caps[:4].tolist()} "
                  f"rows={int(caps.sum())}", flush=True)
            reported.append(1)
        return hidden_p, caps, probs_p

    def combine_preprocess(self, hidden_states):
        state = self.__dict__.get("_pad_moe")
        aux = self.__dict__.get("_pad_aux")
        if state is None or aux is None:
            raise RuntimeError("QWEN_PAD_MOE: combine without a padded dispatch")
        return state.combine(hidden_states, aux)

    dispatcher.dispatch_postprocess = dispatch_postprocess
    dispatcher.combine_preprocess = combine_preprocess
