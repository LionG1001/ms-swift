"""Pipeline expert-parallel all-to-all with GroupGEMM on the copy engine.

Off by default. A 73728 x 2048 bf16 all-to-all is 1.7 ms on shader MCCL and
1.3 ms for the copy-engine collective alone, but the symmetric-window copy
plus the displacement all-gather makes the wrapped call about 5.5 ms. The
2-chunk schedule then takes 9.1 ms for one expert layer against 7.1 ms for
shader dispatch, the expert GEMM, and shader combine. The two-node step
moved from 4.23 s to 6.92 s with this enabled. S5000_ACE_OVERLAP=1 turns it
back on.

Dispatch is split by source rank. Sources [0, ep/2) send first; every rank
receives that half of its expert tokens and runs GroupGEMM on them while
sources [ep/2, ep) send the other half on the copy engine. The two GEMMs see
disjoint tokens, so together they match one grouped GEMM.

Splitting by destination does not do this: a rank would receive its whole
expert input in only one of the two calls, and the GroupGEMM would stay
behind that call.

Shader all-to-all is not used for this exchange. A second stream of
mcclKernel_SendRecv still occupies the multiprocessors, so it does not shorten
the step even when the timeline shows it beside a GEMM.
"""
from __future__ import annotations

import os

import torch

_installed = False
_logged = False
_ORDERS = {}


def _enabled():
    return os.environ.get("S5000_ACE_OVERLAP", "0") == "1"


def _as_list(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    return [int(v) for v in value]


def _order(n_src, n_local, device, major):
    key = (n_src, n_local, major, str(device))
    found = _ORDERS.get(key)
    if found is not None:
        return found
    if major == "expert":
        idx = torch.arange(n_src * n_local, device=device).view(n_src, n_local).t().reshape(-1)
    else:
        idx = torch.arange(n_local * n_src, device=device).view(n_local, n_src).t().reshape(-1)
    _ORDERS[key] = idx
    return idx


def _use(layer):
    if not _enabled():
        return False
    disp = layer.token_dispatcher
    if type(disp).__name__ != "MoEAlltoAllTokenDispatcher":
        return False
    if disp.ep_size < 2 or disp.tp_size != 1 or disp.drop_and_pad:
        return False
    if disp.shared_experts is not None:
        return False
    return True


def _pad(counts, ep, lo, hi):
    out = [0] * ep
    out[lo:hi] = counts[lo:hi]
    return out


class _Plan:
    def __init__(self, layer, hidden, probs):
        from ace_alltoall import all_to_all, wait_tensor
        from megatron.core.transformer.moe.moe_utils import sort_chunks_by_idxs

        self.layer = layer
        self.all_to_all = all_to_all
        self.wait_tensor = wait_tensor
        self.sort_chunks_by_idxs = sort_chunks_by_idxs
        disp = layer.token_dispatcher
        disp.tokens_per_expert = disp._maybe_dtoh_and_synchronize(
            "before_ep_alltoall", disp.tokens_per_expert
        )
        self.group = disp.ep_group
        self.ep = disp.ep_size
        self.mid = self.ep // 2
        self.fused = bool(disp.config.moe_permute_fusion)
        self.in_splits = _as_list(disp.input_splits)
        self.out_splits = _as_list(disp.output_splits)
        if sum(self.in_splits) != hidden.shape[0]:
            raise RuntimeError(
                f"all-to-all input splits sum to {sum(self.in_splits)}, "
                f"permuted tokens are {hidden.shape[0]}"
            )
        if probs.shape[0] != hidden.shape[0]:
            raise RuntimeError(
                f"permuted probs have {probs.shape[0]} rows, tokens have {hidden.shape[0]}"
            )
        counts = disp.num_global_tokens_per_local_expert
        if not torch.is_tensor(counts):
            counts = torch.as_tensor(counts, dtype=torch.long, device=hidden.device)
        self.counts = counts.view(self.ep, disp.num_local_experts)
        if not getattr(disp, "_ace_counts_checked", False):
            got = [int(v) for v in self.counts.sum(1).detach().cpu().tolist()]
            if got != self.out_splits:
                raise RuntimeError(
                    f"tokens from each rank {got} do not match output_splits {self.out_splits}"
                )
            disp._ace_counts_checked = True
        self.hidden = hidden
        self.probs = probs
        self.y = [None, None]

    def _exchange(self, lo, hi):
        # Receive only from this source group. A source inside the group sends
        # its whole permuted tensor; everyone else sends an empty buffer.
        recv_counts = _pad(self.out_splits, self.ep, lo, hi)
        rank = torch.distributed.get_rank(self.group)
        if lo <= rank < hi:
            send_counts = self.in_splits
            hidden_send = self.hidden
            probs_send = self.probs
        else:
            send_counts = [0] * self.ep
            hidden_send = self.hidden[:0]
            probs_send = self.probs[:0]
        hidden = self.all_to_all(hidden_send, self.group, send_counts, recv_counts)
        probs = self.all_to_all(probs_send, self.group, send_counts, recv_counts)
        # Probs are queued after hidden on the same copy-engine stream.
        hidden._ace_event = probs._ace_event
        return hidden, probs, recv_counts

    def launch_chunk(self, index):
        lo, hi = (0, self.mid) if index == 0 else (self.mid, self.ep)
        exchanged = self._exchange(lo, hi)
        if index == 0:
            self.chunk0 = exchanged
        else:
            self.chunk1 = exchanged

    def _wait_chunk(self, index):
        hidden, probs, _ = self.chunk0 if index == 0 else self.chunk1
        self.wait_tensor(hidden)
        self.wait_tensor(probs)

    def _gemm_chunk(self, index):
        lo, hi = (0, self.mid) if index == 0 else (self.mid, self.ep)
        hidden, probs, recv_counts = self.chunk0 if index == 0 else self.chunk1
        rows = sum(recv_counts)
        if rows == 0:
            self.y[index] = hidden
            return
        counts = self.counts[lo:hi]
        order = _order(hi - lo, counts.shape[1], hidden.device, "expert")
        tokens, chunk_probs = self.sort_chunks_by_idxs(
            hidden, counts.reshape(-1), order, probs=probs, fused=self.fused
        )
        tokens_per_expert = counts.sum(0).to(device="cpu")
        out, bias = self.layer.experts(tokens, tokens_per_expert, chunk_probs)
        if bias is not None:
            raise RuntimeError("ACE overlap does not support expert bias")
        self.y[index] = out

    def run_gemms(self):
        # Chunk 1's all-to-all is in flight on the copy engine during chunk 0's GEMM.
        self._wait_chunk(0)
        self.launch_chunk(1)
        self._gemm_chunk(0)
        self._wait_chunk(1)
        self._gemm_chunk(1)
        if self.y[0].shape[0] == 0 and self.y[1].shape[0] == 0:
            # Neither chunk had tokens. One empty call keeps expert weights
            # in the autograd graph; calling it on top of a real GEMM would
            # add a second zero-sized matmul.
            hidden, probs, _ = self.chunk0
            out, bias = self.layer.experts(
                hidden, torch.zeros(self.counts.shape[1], dtype=torch.long), probs
            )
            if bias is not None:
                raise RuntimeError("ACE overlap does not support expert bias")
            self.y[0] = out

    def _unsort(self, index):
        lo, hi = (0, self.mid) if index == 0 else (self.mid, self.ep)
        tokens = self.y[index]
        counts = self.counts[lo:hi]
        if tokens.shape[0] == 0:
            return tokens
        order = _order(hi - lo, counts.shape[1], tokens.device, "source")
        restored, _ = self.sort_chunks_by_idxs(
            tokens, counts.t().reshape(-1), order, fused=self.fused
        )
        return restored

    def combine(self):
        first = self._unsort(0)
        c0 = self._combine_chunk(0, first)
        second = self._unsort(1)
        c1 = self._combine_chunk(1, second)
        self.wait_tensor(c0)
        self.wait_tensor(c1)
        return torch.cat((c0, c1), dim=0)

    def _combine_chunk(self, index, tokens):
        lo, hi = (0, self.mid) if index == 0 else (self.mid, self.ep)
        # Send this source group's tokens back to those sources. A rank only
        # receives in the group it belongs to, and that receive is its whole
        # combine result; the other chunk contributes zero rows.
        send_counts = _pad(self.out_splits, self.ep, lo, hi)
        rank = torch.distributed.get_rank(self.group)
        if lo <= rank < hi:
            recv_counts = self.in_splits
        else:
            recv_counts = [0] * self.ep
        return self.all_to_all(tokens, self.group, send_counts, recv_counts)


def _dispatch(self, hidden_states, probs):
    global _logged
    if not _use(self):
        return self._ace_orig_dispatch(hidden_states, probs)
    if not _logged and torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        print(
            "ace overlap: 2-chunk expert all-to-all on the copy engine, "
            "overlapped with grouped GEMM",
            flush=True,
        )
        _logged = True
    plan = _Plan(self, hidden_states, probs)
    plan.launch_chunk(0)
    self._ace_plan = plan
    return hidden_states, probs


def _routed_experts_compute(self, hidden_states, probs):
    plan = getattr(self, "_ace_plan", None)
    if plan is None:
        return self._ace_orig_compute(hidden_states, probs)
    plan.run_gemms()
    # The grouped GEMM outputs stay on the plan. combine() consumes them.
    return plan.y[0], None


def _combine(self, output):
    plan = getattr(self, "_ace_plan", None)
    if plan is None:
        return self._ace_orig_combine(output)
    combined = plan.combine()
    self._ace_plan = None
    return combined


def install():
    global _installed
    if _installed or not _enabled():
        return
    from megatron.core.transformer.moe.moe_layer import MoELayer

    MoELayer._ace_orig_dispatch = MoELayer.dispatch
    MoELayer._ace_orig_compute = MoELayer.routed_experts_compute
    MoELayer._ace_orig_combine = MoELayer.combine
    MoELayer.dispatch = _dispatch
    MoELayer.routed_experts_compute = _routed_experts_compute
    MoELayer.combine = _combine
    _installed = True
