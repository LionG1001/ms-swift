"""Which CPU ops (and with what arguments) overlap the big GPU idle gaps?

Loads a torch.profiler trace, finds kernel-idle gaps above a threshold inside the
step span, then prints the outermost CPU ops overlapping each gap with their args,
so we can tell a dataloader shuffle from a collate or an audio decode.

usage: python3 trace_gap_ops.py TRACE_JSON [min_gap_ms]
"""
import json
import sys
from collections import Counter, defaultdict


def args_summary(ev):
    a = ev.get("args") or {}
    keys = ("Input Dims", "Input type", "Concrete Inputs", "dim", "sizes", "N", "numel")
    out = []
    for k in keys:
        if k in a:
            v = a[k]
            if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
                out.append(f"{k}={v[0]}")
            else:
                out.append(f"{k}={v}")
    return " ".join(str(x)[:90] for x in out)


def main(path, min_ms=20.0):
    ev = json.load(open(path, encoding="utf-8"))["traceEvents"]
    xs = [e for e in ev if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kern = sorted((e["ts"], e["ts"] + e["dur"]) for e in xs if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
    merged = []
    for s, e in kern:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    gaps = []
    for i in range(1, len(merged)):
        d = merged[i][0] - merged[i - 1][1]
        if d >= min_ms * 1000:
            gaps.append((merged[i - 1][1], merged[i][0], d / 1000))
    print(f"gaps >= {min_ms} ms: {len(gaps)}, total {sum(g[2] for g in gaps) / 1000:.2f} s")
    cpu = [e for e in xs if e.get("cat") in ("cpu_op", "user_annotation", "runtime", "python_function")]
    cpu.sort(key=lambda e: e["ts"])
    # parent map for cpu ops by nesting
    for start, end, ms in gaps[:6]:
        over = [e for e in cpu if e["ts"] < end and e["ts"] + e["dur"] > start]
        if not over:
            print(f"\n=== gap {ms:.1f} ms at {start / 1e6:.1f} s: no CPU op overlap ===")
            continue
        mins = min(e["ts"] for e in over)
        # keep the outermost: ops that start at (or near) the earliest and span most of the gap
        outer = [e for e in over if e["ts"] <= mins + 2000]
        print(f"\n=== gap {ms:.1f} ms at {start / 1e6:.1f} s: {len(over)} CPU ops overlapping ===")
        ids = {e.get("args", {}).get("External id") for e in over}
        for e in outer[:14]:
            print(f"  {e['name'][:70]:<70} {e['dur'] / 1000:8.1f} ms  {args_summary(e)[:110]}")
        cnt = Counter(e["name"] for e in over)
        print("  -- all overlapping op names:", ", ".join(f"{k}({v})" for k, v in cnt.most_common(8)))
    agg = defaultdict(float)
    for start, end, ms in gaps:
        seen = set()
        for e in cpu:
            if e["ts"] < end and e["ts"] + e["dur"] > start and e["name"] not in seen:
                seen.add(e["name"])
                agg[e["name"]] += e["dur"] / 1e6
    print("\n=== total overlapping CPU op time across all gaps (top 12) ===")
    for name, sec in sorted(agg.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {sec:8.2f} s  {name[:80]}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 20.0)
