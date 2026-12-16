"""Reuse the dispatcher's device row counts for MATE expert gradients."""
import torch
from collections import Counter, OrderedDict
from threading import Lock


class ExpertSplits:
    """A bounded set of immutable INT32 vectors shared with the autograd worker."""

    def __init__(self, capacity=128):
        if capacity < 1:
            raise ValueError('Expected a positive split cache size')
        self.capacity = capacity
        self.counts = Counter()
        self._lock = Lock()
        self._entries = OrderedDict()

    def publish(self, host, splits):
        # Both values are derived from the same mask. The dispatch event must have
        # completed before reading the pinned CPU copy or publishing to another stream.
        key = (splits.device, tuple(host.tolist()))
        with self._lock:
            self._entries[key] = splits
            self._entries.move_to_end(key)
            if len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
                self.counts['evictions'] += 1
            self.counts['published'] += 1

    def get(self, rows, device):
        # A layer number or the total row count cannot identify an in-flight microbatch.
        with self._lock:
            splits = self._entries.get((device, tuple(rows)))
            self.counts['miss' if splits is None else 'hit'] += 1
        if splits is None:
            return torch.tensor(rows, dtype=torch.int32, device=device)
        # The cache may evict this allocation before a queued MATE kernel finishes.
        if device.type == 'musa':
            splits.record_stream(torch.musa.current_stream(device))
        return splits
