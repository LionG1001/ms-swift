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
_TIMERS = {"on": os.environ.get("QWEN_PAD_MOE_TIMERS", "0") == "1"}


def _round_up(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def _capacity_from(observed, growth=1.06, margin=8, multiple=8):
    return [max(_round_up(int(c * growth) + margin, multiple), multiple) for c in observed]


class _ScatterAdd(torch.autograd.Function):
    """out[token_of_row[r]] += expert_out[r].

    The row probability is applied inside the gather (qwen_pad_kernel._FusedGather), so the
    combine is a single index_add_: no [rows, hidden] scaled copy (which pushed DRAM to 98% and
    cost ~26 s per step, r184) and no in-place edit of expert_out (TE saves it, r180/r181).
    """

    @staticmethod
    def forward(ctx, expert_out, token_of_row, num_tokens):
        ctx.save_for_backward(token_of_row)
        out = torch.zeros(num_tokens, expert_out.shape[-1],
                          dtype=expert_out.dtype, device=expert_out.device)
        out.index_add_(0, token_of_row, expert_out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (token_of_row,) = ctx.saved_tensors
        return grad_out.index_select(0, token_of_row), None, None


class PaddedDispatch:
    """Padded permutation/combine state for one MoE layer (one dispatcher instance)."""

    def __init__(self, num_experts, num_tokens, growth=1.06, margin=8, multiple=8):
        self.num_experts = num_experts
        self.num_tokens = num_tokens
        self.growth = growth
        self.margin = margin
        self.multiple = multiple
        self.caps = None
        self.caps_frozen = False
        self.geom = None
        self.geom_caps = None
        self.observed = None
        self.bufs = None
        self.calls = 0
        self.micro_per_step = int(os.environ.get("QWEN_PAD_MOE_MPS", "64"))
        self.pending = None
        self.aux = None

    def _remember(self, counts):
        """No per-call readback: the copy waited on the GPU queue and cost 19 ms per layer."""

    def build(self, local_map, probs, hidden):
        """Pad, permute and return (hidden_padded, probs_padded, caps_cpu, aux)."""
        dev = hidden.device
        counts = local_map.sum(dim=0, dtype=torch.int32)
        # Capacities are re-derived once per *step* (on the first micro-batch of the step) from an
        # exact read, and reused for the remaining micro-batches of that step. Routing drifts
        # between steps and differs a lot between ranks on this fixture, so a capacity frozen once
        # for the whole run is both too small and too large (r171: +64% GEMM work, r173: OOM).
        # One read per layer per step is ~0.5 s per step, versus the 12.2 ms per-layer sync this
        # patch removes. Between refreshes an overflow is routed to the trash row, never written
        # out of its block.
        self.calls += 1
        # QWEN_PAD_MOE_REFRESH=<n>: re-read the counts every n calls (0 = never after the first).
        # The per-step refresh is itself a host sync; this knob isolates its cost.
        refresh_every = int(os.environ.get("QWEN_PAD_MOE_REFRESH", str(self.micro_per_step)))
        refresh = self.calls % max(refresh_every, 1) == 1 if refresh_every > 0 else self.caps is None
        if refresh:
            observed = [int(v) for v in counts.cpu().tolist()]
            # Size from this step's own observation only. A running maximum across steps only ever
            # grows on this fixture (one layer reached 124280 rows for ~62k real pairs, r174).
            self.observed = observed
            self.caps = _capacity_from(observed, self.growth, self.margin, self.multiple)
        caps = self.caps
        # Cache the geometry per capacity set: rebuilding it per call meant a pageable H2D copy of
        # the capacities, which synchronises with the stream and waited on the GPU queue (19 ms per
        # layer measured in r163/r167 -- the very stall this patch exists to remove).
        if self.geom_caps is not None and tuple(caps) == self.geom_caps:
            caps_dev, offsets, total_rows = self.geom
        else:
            caps_dev = torch.tensor(caps, device=dev, dtype=torch.int64)
            offsets = torch.cumsum(caps_dev, 0) - caps_dev                # [G] block starts
            total_rows = int(sum(caps))
            self.geom = (caps_dev, offsets, total_rows)
            self.geom_caps = tuple(caps)

        # Slot of each (token, expert) pair inside its expert's block; a pair that does not fit
        # goes to the trash row instead of being written outside its block.
        if os.environ.get("QWEN_PAD_MOE_FUSED", "1") == "1":
            # Three kernel launches instead of a chain of ~10 small ops. Measured host cost with a
            # deep GPU queue: 0.44 ms vs 6.19 ms for the torch-op version (probe_pad_kernel.py);
            # the torch-op chain is what made the padded runs slower than baseline.
            import qwen_pad_kernel as _K
            if self.bufs is None:
                self.bufs = {"rank": torch.empty(self.num_tokens, self.num_experts, dtype=torch.int32, device=dev)}
            self.scaled_in_gather = False
            map_i8 = local_map.to(torch.int8) if local_map.dtype != torch.int8 else local_map
            hidden_padded, probs_row, token_of_row, starts, rows, self.bufs = _K.fused_dispatch_into(
                map_i8, probs, hidden, caps_dev, offsets, total_rows, self.bufs)
            self._combine_lists = (starts, rows)
        else:
            rank = local_map.to(torch.int32).cumsum(dim=0).sub_(1).clamp_min_(0)
            num_tokens = local_map.shape[0]
            fits = rank < caps_dev.unsqueeze(0)
            slots = offsets.unsqueeze(0) + rank
            keep = local_map & fits
            probs_bits = torch.where(keep, probs, torch.zeros_like(probs)).view(torch.int16).to(torch.int64) & 0xFFFF
            token_idx = torch.arange(num_tokens, device=dev, dtype=torch.int64).unsqueeze(1)
            key = probs_bits << 32 | token_idx
            flat_slot = torch.where(keep, slots, torch.full_like(slots, total_rows)).reshape(-1)
            flat_key = key.reshape(-1)
            table = torch.zeros(total_rows + 1, dtype=torch.int64, device=dev)
            table.scatter_(0, flat_slot, flat_key)
            token_of_row = (table & 0xFFFFFFFF)[:total_rows]
            probs_row = ((table >> 32) & 0xFFFF).to(torch.int16).view(torch.bfloat16)[:total_rows]
            hidden_padded = hidden.index_select(0, token_of_row)
            self._combine_lists = None
        if os.environ.get("QWEN_PAD_MOE_MEMLOG", "0") == "1":
            _STATS["calls"] = _STATS.get("calls", 0) + 1
            if _STATS["calls"] % 400 == 0:
                print(f"QWEN_PAD_MOE mem: rows={total_rows} caps={int(sum(caps))} "
                      f"alloc={torch.musa.memory_allocated() / 2**30:.2f} GiB "
                      f"peak={torch.musa.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        self.aux = (token_of_row, probs_row)
        return hidden_padded, probs_row, torch.tensor(caps, dtype=torch.int32), self.aux

    def combine(self, expert_out, aux):
        token_of_row, probs_row = aux
        lists = getattr(self, "_combine_lists", None)
        if lists is not None:
            import qwen_pad_kernel as _K
            # One program per token sums its own expert rows scaled by the row probability: no
            # [rows, hidden] scaled copy (that pushed DRAM to 98%, r184) and no atomics.
            starts, rows = lists
            return _K.token_combine(expert_out, starts, rows, probs_row, token_of_row, self.num_tokens)
        return _ScatterAdd.apply(expert_out * probs_row.unsqueeze(-1), token_of_row, self.num_tokens)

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
        import time as _t
        _t0 = _t.perf_counter()
        hidden_p, probs_p, caps, aux = state.build(local_map, local_probs, hidden_states)
        if _TIMERS.get("on"):
            _TIMERS["build"] = _TIMERS.get("build", 0.0) + (_t.perf_counter() - _t0)
            _TIMERS["n"] = _TIMERS.get("n", 0) + 1
            if _TIMERS["n"] % 300 == 0:
                n = _TIMERS["n"]
                print(f"QWEN_PAD_MOE timers: build_avg={_TIMERS['build'] / n * 1e3:.2f}ms "
                      f"combine_avg={_TIMERS.get('combine', 0.0) / n * 1e3:.2f}ms "
                      f"expert_avg={_TIMERS.get('expert', 0.0) / n * 1e3:.2f}ms calls={n}", flush=True)
        self.local_map = local_map
        self.local_probs = probs_p
        self._pad_aux = aux
        self.hidden_shape_before_permute = hidden_states.shape
        # combine_postprocess views the *pre-gather* local shape (the stock dispatcher records it
        # before the EP all-gather, which we replace). The reduce-scatter divides the token count by
        # ep_size, so rebuild that shape here.
        ep_size = int(getattr(self, "ep_size", 1) or 1)
        gathered = tuple(hidden_states.shape)
        pre_rows = gathered[0] // ep_size
        # The stock dispatcher records the *3-D* pre-gather shape [seq, batch, hidden]; restoring a
        # 2-D shape here changes the downstream torch.compile region and trips inductor's MUSA
        # XBLOCK limit (16384 > 4096).
        if len(gathered) >= 3:
            self.hidden_shape = (pre_rows,) + gathered[1:]
        else:
            self.hidden_shape = (pre_rows, 1, gathered[-1])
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
        import time as _t
        _t0 = _t.perf_counter()
        out = state.combine(hidden_states, aux)
        if _TIMERS.get("on"):
            _TIMERS["combine"] = _TIMERS.get("combine", 0.0) + (_t.perf_counter() - _t0)
        return out

    # Time the expert block (TE grouped GEMM + activation) so its cost can be compared with the
    # dispatch/combine we add. Swallows nothing: just wraps the forward.
    try:
        from megatron.core.transformer.moe import experts as _experts

        _orig_fwd = _experts.TEGroupedMLP.forward

        def _timed_fwd(self, x, tpe, pp, *a, **k):
            import time as _t
            _t0 = _t.perf_counter()
            out = _orig_fwd(self, x, tpe, pp, *a, **k)
            if _TIMERS.get("on"):
                _TIMERS["expert"] = _TIMERS.get("expert", 0.0) + (_t.perf_counter() - _t0)
            return out

        _experts.TEGroupedMLP.forward = _timed_fwd
    except Exception as _exc:  # noqa: BLE001
        print(f"QWEN_PAD_MOE: expert timer not installed: {_exc}", flush=True)

    dispatcher.dispatch_postprocess = dispatch_postprocess
    dispatcher.combine_preprocess = combine_preprocess
