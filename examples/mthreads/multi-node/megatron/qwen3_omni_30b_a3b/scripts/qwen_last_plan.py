"""Derive a bounded last-block selection from shifted CPU labels in sequence-major order."""
import torch
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

S, N, BATCH = 8192, 1024, 2
pending = deque()
active = None
used = 0


@dataclass(frozen=True)
class Plan:
    prefix: int
    indices: torch.Tensor
    mapped: torch.Tensor
    valid: torch.Tensor

    @property
    def suffix(self):
        return self.prefix + S - N

    def pick(self, t):
        if t.shape[:2] != (S, BATCH):
            raise ValueError('Expected SB layout')
        if self.prefix:
            return torch.cat((t[:self.prefix], t[self.suffix:]), dim=0)
        return t.flatten(0, 1).index_select(0, self.indices).view(N, BATCH, *t.shape[2:])


@lru_cache(maxsize=8)
def build(key, device):
    positions = torch.frombuffer(bytearray(key), dtype=torch.long)
    if positions.numel() > N * BATCH or not positions.numel():
        raise RuntimeError('Compact last block requires 1..2048 supervised rows per microbatch')
    if positions[0] < 0 or positions[-1] >= S * BATCH or not (positions[:-1] < positions[1:]).all():
        raise ValueError('Invalid shifted supervision indices')
    valid = torch.zeros(S * BATCH, dtype=torch.bool, device='cpu')
    valid[positions] = True
    # Try all aligned causal windows. Irregular supervision uses dense attention backward.
    cuts = torch.arange(16, N, 16, device='cpu')
    left = torch.searchsorted(positions, cuts * BATCH)
    right = torch.searchsorted(positions, (cuts + S - N) * BATCH)
    feasible = cuts[left == right]
    if feasible.numel():
        a = int(feasible[0])
        ids = torch.cat((torch.arange(a * BATCH,
                                      device='cpu'), torch.arange((a + S - N) * BATCH, S * BATCH, device='cpu')))
    else:
        a = 0
        other = (~valid).nonzero(as_tuple=True)[0][:N * BATCH - positions.numel()]
        ids = torch.cat((positions, other)).sort().values
    mapped = torch.searchsorted(ids, positions)
    if not torch.equal(ids[mapped], positions):
        raise RuntimeError('Incomplete supervision in compact block')
    return Plan(a, ids.to(device), mapped.to(device), valid.view(S, BATCH))


def enqueue(labels, positions):
    if labels.shape != (BATCH, S) or positions.dtype != torch.int64 or not positions.numel():
        raise ValueError('Invalid shifted labels')
    plan = build(positions.contiguous().numpy().tobytes(), labels.device)
    labels._omni_last_plan = plan
    pending.append((labels, plan))


def begin():
    global active
    if active is not None or not pending:
        raise RuntimeError('Missing or nested last-block supervision')
    active = pending.popleft()
    return active[1]


def end(labels):
    global active, used
    if active is None or active[0] is not labels or active[1] is not getattr(labels, '_omni_last_plan', None):
        raise RuntimeError('Cross-microbatch supervision mismatch')
    plan = active[1]
    active = None
    used += 1
    return plan
