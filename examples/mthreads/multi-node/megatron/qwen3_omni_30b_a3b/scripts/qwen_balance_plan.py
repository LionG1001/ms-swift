"""Choose a bounded number of disjoint exchanges from the previous interval's traffic."""


def choose(counts, limit=4, threshold=1.04):
    if not counts or not counts[0] or len({len(c) for c in counts}) != 1:
        raise ValueError('expected a nonempty rectangular EP histogram')
    if any(n < 0 for c in counts for n in c):
        raise ValueError('negative traffic')
    loads = list(map(sum, counts))
    average = sum(loads) / len(loads)
    result = []
    used = set()
    for _ in range(limit):
        if max(loads) <= threshold * average:
            break
        best = None
        for a, heavy in enumerate(counts):
            if loads[a] != max(loads):
                continue
            for b, light in enumerate(counts):
                diff = loads[a] - loads[b]
                if diff <= 0:
                    continue
                for i, x in enumerate(heavy):
                    if (a, i) in used:
                        continue
                    for j, y in enumerate(light):
                        if (b, j) in used:
                            continue
                        gap = x - y
                        # Exchanging x for y decreases the sum of squared rank
                        # loads by twice this amount. Ties retain loop order.
                        improvement = gap * (diff - gap)
                        if improvement > 0 and (best is None or improvement > best[0]):
                            best = (improvement, a, i, b, j, gap)
        if best is None:
            break
        _, a, i, b, j, gap = best
        used.update(((a, i), (b, j)))
        loads[a] -= gap
        loads[b] += gap
        result.append((a, i, b, j))
    return tuple(result)


def remap(values, swaps):
    output = [list(v) for v in values]
    for a, i, b, j in swaps:
        output[a][i], output[b][j] = output[b][j], output[a][i]
    return output


def itinerary(plans, rank, peers):
    # Symmetric pairs have identical send and receive lengths in each direction.
    buckets = [[] for _ in range(peers)]
    for layer, swaps in enumerate(plans):
        for a, i, b, j in swaps:
            if a == rank:
                buckets[b].append((layer, i))
            elif b == rank:
                buckets[a].append((layer, j))
    return buckets
