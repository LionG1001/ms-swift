"""Trace summary for pipeline-parallel runs: GPU busy vs wall, CPU-side collective waits, top kernels.

Usage: python trace_pp_summary.py trace_rank0.json
"""
import json
import re
import sys
from collections import defaultdict


def union(iv):
    iv.sort()
    tot = 0.0
    cs = ce = None
    for s, e in iv:
        if cs is None:
            cs, ce = s, e
        elif s <= ce:
            ce = max(ce, e)
        else:
            tot += ce - cs
            cs, ce = s, e
    return tot + (ce - cs) if cs is not None else 0.0


def main(path):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    t0 = min(e["ts"] for e in ev)
    t1 = max(e["ts"] + e["dur"] for e in ev)
    span = (t1 - t0) / 1e6
    kern = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    busy = union([(e["ts"], e["ts"] + e["dur"]) for e in kern]) / 1e6
    print(f"trace span {span:.2f}s, GPU busy(union) {busy:.2f}s ({100 * busy / span:.0f}%), events {len(ev)}")
    agg = defaultdict(lambda: [0, 0.0])
    for e in kern:
        n = re.sub(r"[(<].*", "", e["name"])[:72]
        agg[n][0] += 1
        agg[n][1] += e["dur"] / 1e3
    print("--- top GPU kernels (ms, count) ---")
    for n, (c, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:16]:
        print(f"{ms:9.0f} ms x{c:5d} {n}")
    # CPU-side: python_function / cpu_op names that wrap collectives or waits
    cpu = [e for e in ev if e.get("cat") in ("cpu_op", "user_annotation", "python_function")]
    agg2 = defaultdict(lambda: [0, 0.0, 0.0])
    for e in cpu:
        n = e["name"]
        if re.search(r"c10d|all_reduce|reduce_scatter|all_gather|barrier|send|recv|synchronize|wait|collective|optimizer|adam|clip_grad|forward_backward|train_step", n, re.I):
            key = re.sub(r"[(<].*", "", n)[:70]
            a = agg2[key]
            a[0] += 1
            a[1] += e["dur"] / 1e3
            a[2] = max(a[2], e["dur"] / 1e3)
    print("--- CPU-side ops of interest (total ms, count, max ms) ---")
    for n, (c, ms, mx) in sorted(agg2.items(), key=lambda kv: -kv[1][1])[:18]:
        print(f"{ms:9.0f} ms x{c:4d} max {mx:8.0f} ms {n}")
    # idle gaps on the GPU stream longer than 50 ms
    iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in kern)
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    gaps = [(merged[i + 1][0] - merged[i][1]) / 1e3 for i in range(len(merged) - 1)]
    big = [g for g in gaps if g > 50]
    print(f"--- GPU idle: total {sum(gaps) / 1e3:.2f}s; gaps>50ms: {len(big)} totalling {sum(big) / 1e3:.2f}s; largest {[round(g) for g in sorted(big, reverse=True)[:8]]} ms")


if __name__ == "__main__":
    main(sys.argv[1])
