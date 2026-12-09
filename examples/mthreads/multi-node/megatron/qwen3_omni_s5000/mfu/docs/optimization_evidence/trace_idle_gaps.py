"""GPU idle gaps in a torch.profiler trace: where does the GPU wait?

Usage: python trace_idle_gaps.py trace_rank8.json [min_gap_ms=0.3]
Merges kernel/memcpy/memset intervals, measures every gap, buckets by size and
attributes the large ones to (preceding kernel -> following kernel) pairs.
"""
import json
import re
import sys
from collections import defaultdict


def main(path, min_gap_ms=0.3):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kern = sorted([(e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")])
    t0, t1 = kern[0][0], max(k[1] for k in kern)
    merged = []
    for s, e, n in kern:
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
                merged[-1][2] = n
        else:
            merged.append([s, e, n])
    gaps = []
    for i in range(1, len(merged)):
        g = (merged[i][0] - merged[i - 1][1]) / 1e3
        if g > 0:
            gaps.append((g, merged[i - 1][2], merged[i][2], merged[i][0]))
    span = (t1 - t0) / 1e3
    total = sum(g[0] for g in gaps)
    short = lambda n: re.sub(r"[(<].*", "", n)[:48]
    print(f"span {span / 1e3:.2f}s, idle {total / 1e3:.2f}s ({100 * total / span:.0f}%), gaps {len(gaps)}")
    buckets = [(0, 0.01), (0.01, 0.1), (0.1, 1), (1, 10), (10, 1e9)]
    print("--- idle by gap size (ms): total ms, count ---")
    for lo, hi in buckets:
        sel = [g[0] for g in gaps if lo <= g[0] < hi]
        print(f"  {lo:>5}-{hi if hi < 1e9 else 'inf':<5}: {sum(sel):8.0f} ms, {len(sel):6d} gaps")
    print(f"--- gaps >= {min_gap_ms} ms attributed to (after -> before) ---")
    agg = defaultdict(lambda: [0, 0.0])
    for g, prev, nxt, ts in gaps:
        if g >= min_gap_ms:
            key = (short(prev), short(nxt))
            agg[key][0] += 1
            agg[key][1] += g
    for (prev, nxt), (c, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:14]:
        print(f"  {ms:8.0f} ms  n={c:5d}  after [{prev}] -> before [{nxt}]")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.3)
