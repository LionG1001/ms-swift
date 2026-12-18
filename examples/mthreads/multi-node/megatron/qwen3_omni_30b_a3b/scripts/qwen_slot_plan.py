"""Place cyclic MATE weight-gradient tiles without changing expert ownership."""
from functools import lru_cache
from itertools import permutations


@lru_cache(None)
def _assignments(period):
    # Only bins with the same number of slots may trade positions.
    extra = 32 % period
    return tuple(a + b for a in permutations(range(extra)) for b in permutations(range(extra, period)))


def plan(rows, mps=60):
    # 48 FC1 and 24 FC2 tiles per expert repeat every 5 (60 MPs) or 7 (56 MPs) experts.
    if mps not in (56, 60):
        raise ValueError('Expected 56 or 60 MPs')
    period = 5 if mps == 60 else 7
    base, extra = divmod(32, period)
    assert len(rows) == 32
    loads = [0] * period
    slots = [[] for _ in loads]
    for i in sorted(range(len(rows)), key=lambda i: -rows[i]):
        available = (j for j in range(period) if len(slots[j]) < base + (j < extra))
        b = min(available, key=lambda j: (loads[j], len(slots[j]), j))
        slots[b].append(i)
        loads[b] += (rows[i] + 127) // 128

    # FC1 omits one bin per MP. FC2 covers two or three bins, respectively.
    # Measured in units of gcd(24, mps), the start advances by 2 mod 5 or
    # 3 mod 7. In both cases a step of two bins moves the start back one unit.
    def service(ix):
        if period == 5:
            return max(loads[ix[j]] + loads[ix[(j + 2) % 5]] for j in range(5))
        return max(loads[ix[j]] + loads[ix[(j + 2) % 7]] + loads[ix[(j + 4) % 7]] for j in range(7))

    ix = min(_assignments(period), key=service)
    order = [slots[ix[i % period]][i // period] for i in range(32)]
    assert sorted(order) == list(range(32))
    return order
