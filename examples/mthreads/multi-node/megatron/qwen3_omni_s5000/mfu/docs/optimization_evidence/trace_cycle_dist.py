"""Distribution of per-micro-batch pipeline cycles in a torch.profiler trace.

Uses the HtoD anchors (activation received) like trace_cycle.py, but reports the full
distribution (median/mean/p90) of cycle length and GPU idle, plus the biggest cycles,
so jitter can be separated from steady-state cost.

usage: python3 trace_cycle_dist.py TRACE_JSON
"""
import json
import statistics as st
import sys


def main(path):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kern = sorted([(e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")])
    merged = []
    for s, e in kern:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    h2d = sorted(e["ts"] for e in ev if e.get("cat") == "gpu_memcpy" and "HtoD" in e["name"] and e["dur"] > 200)
    print(f"span {merged[-1][1] / 1e6 - merged[0][0] / 1e6:.2f} s, big HtoD anchors: {len(h2d)}")
    # idle inside each anchor interval
    rows = []
    for a, b in zip(h2d, h2d[1:]):
        lo, hi = a, b
        busy = sum(max(0, min(e, hi) - max(s, lo)) for s, e in merged if s < hi and e > lo)
        total = (hi - lo) / 1000.0
        rows.append((total, total - busy / 1000.0))
    rows = [r for r in rows if r[0] > 50]        # drop degenerate anchors
    if not rows:
        return
    cyc = [r[0] for r in rows]
    idle = [r[1] for r in rows]
    print(f"cycles n={len(rows)}")
    print(f"cycle ms : median {st.median(cyc):7.1f}  mean {st.mean(cyc):7.1f}  p10 {sorted(cyc)[len(cyc)//10]:7.1f}  p90 {sorted(cyc)[9*len(cyc)//10]:7.1f}  max {max(cyc):7.1f}")
    print(f"idle  ms : median {st.median(idle):7.1f}  mean {st.mean(idle):7.1f}  p90 {sorted(idle)[9*len(idle)//10]:7.1f}  max {max(idle):7.1f}")
    print(f"idle share: median {100 * st.median(idle) / st.median(cyc):5.1f}%  mean {100 * st.mean(idle) / st.mean(cyc):5.1f}%")
    # how much of the total time the slowest 10% / 20% of cycles account for
    total = sum(cyc)
    srt = sorted(rows, key=lambda r: -r[0])
    for frac in (0.05, 0.1, 0.2):
        k = max(1, int(len(srt) * frac))
        print(f"slowest {int(frac * 100):2d}% cycles ({k}): {sum(r[0] for r in srt[:k]) / 1000:.1f} s of {total / 1000:.1f} s "
              f"({100 * sum(r[0] for r in srt[:k]) / total:.0f}%), idle in them {sum(r[1] for r in srt[:k]) / 1000:.1f} s")
    print("biggest cycles (cycle ms, idle ms):", [(round(r[0]), round(r[1])) for r in srt[:6]])
    # if every cycle ran at the median, the step would take:
    print(f"=> at the median cycle the step would be {st.median(cyc) / 1000 * len(rows):.1f} s "
          f"for {len(rows) + 1} micro-batches; at the mean {st.mean(cyc) / 1000 * len(rows):.1f} s")


if __name__ == "__main__":
    main(sys.argv[1])
