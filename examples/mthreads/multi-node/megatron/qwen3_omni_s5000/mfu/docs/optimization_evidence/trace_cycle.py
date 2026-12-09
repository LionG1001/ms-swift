"""Steady-state cycle structure of a pipeline stage from its trace.

Usage: python trace_cycle.py trace_rank8.json
Takes the Memcpy HtoD events (received activations uploaded) and DtoH events (sends staged)
as anchors and prints, for consecutive HtoD anchors in the middle of the trace:
GPU busy time and idle time from one HtoD to the next, and the largest idle gap in between.
"""
import json
import sys


def main(path):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kern = sorted([(e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")])
    h2d = sorted(e["ts"] for e in ev if e.get("cat") == "gpu_memcpy" and "HtoD" in e["name"] and e["dur"] > 200)
    d2h = sorted(e["ts"] for e in ev if e.get("cat") == "gpu_memcpy" and "DtoH" in e["name"] and e["dur"] > 200)
    print(f"big HtoD: {len(h2d)}, big DtoH: {len(d2h)}")
    if len(h2d) < 6:
        return
    merged = []
    for s, e, n in kern:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    rows = []
    for i in range(2, len(h2d) - 2):
        a, b = h2d[i], h2d[i + 1]
        busy = sum(min(e, b) - max(s, a) for s, e in merged if e > a and s < b) / 1e3
        cycle = (b - a) / 1e3
        # largest idle gap inside [a, b]
        best = 0.0
        best_at = None
        last = a
        for s, e in merged:
            if s >= b:
                break
            if s > last:
                g = (s - last) / 1e3
                if g > best:
                    best, best_at = g, (last - a) / 1e3
            last = max(last, e)
        if b > last:
            g = (b - last) / 1e3
            if g > best:
                best, best_at = g, (last - a) / 1e3
        sends = sum(1 for t in d2h if a < t < b)
        rows.append((cycle, busy, cycle - busy, best, best_at, sends))
    print("cycle(ms)  busy(ms)  idle(ms)  largest_gap(ms) @offset  sends_in_cycle")
    for r in rows[len(rows) // 3: -len(rows) // 3]:
        print(f"{r[0]:9.1f} {r[1]:9.1f} {r[2]:9.1f} {r[3]:9.1f} @{r[4]:8.1f}  {r[5]}")


if __name__ == "__main__":
    main(sys.argv[1])
