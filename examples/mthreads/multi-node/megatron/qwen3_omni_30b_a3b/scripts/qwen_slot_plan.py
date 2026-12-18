def plan(rows):
    # 48 and 24 tiles per expert modulo 60 each cycle through 5 positions.
    # Keep the 7,7,6,6,6 capacities, and pair high-cost experts with smaller ones.
    assert len(rows) == 32
    loads = [0] * 5
    slots = [[] for _ in loads]
    for i in sorted(range(len(rows)), key=lambda i: -rows[i]):
        b = min((j for j in range(5) if len(slots[j]) < 6 + (j < 2)), key=lambda j: (loads[j], len(slots[j]), j))
        slots[b].append(i)
        loads[b] += (rows[i] + 127) // 128
    # FC1's worst MP omits the lightest bin. FC2's worst MP sums two bins.
    # Relabel bins of the same capacity to minimize the latter with no movement between ranks.
    from itertools import permutations

    def service(ix):
        return max(loads[ix[j]] + loads[ix[(j + 2) % 5]] for j in range(5))

    ix = min((a + b for a in permutations([0, 1]) for b in permutations([2, 3, 4])), key=service)
    order = [slots[ix[i % 5]][i // 5] for i in range(32)]
    assert sorted(order) == list(range(32))
    return order
