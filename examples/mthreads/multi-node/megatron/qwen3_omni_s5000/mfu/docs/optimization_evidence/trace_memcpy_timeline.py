"""Timeline facts for gpu_memcpy events: real occupancy (union) vs summed durations,
sizes by direction, and where the copies sit relative to the kernel span.
Usage: python trace_memcpy_timeline.py trace_rank0.json
"""

import json
import sys
from collections import defaultdict


def union(intervals):
    intervals.sort()
    total, cur_s, cur_e = 0.0, None, None
    for s, e in intervals:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_s is not None:
        total += cur_e - cur_s
    return total


def main(path):
    events = json.load(open(path, encoding="utf-8"))["traceEvents"]
    x = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kernels = [e for e in x if e.get("cat") == "kernel"]
    kspan = (min(e["ts"] for e in kernels), max(e["ts"] + e["dur"] for e in kernels))
    copies = [e for e in x if e.get("cat") == "gpu_memcpy"]
    by = defaultdict(lambda: [0, 0.0, []])
    for c in copies:
        key = (c["name"].split("(")[0].strip(), f"{c.get('args', {}).get('bytes', 0) / 1e6:.1f}MB")
        by[key][0] += 1
        by[key][1] += c["dur"] / 1e6
        by[key][2].append((c["ts"], c["ts"] + c["dur"]))
    print(f"kernel span {kspan[1] - kspan[0]:.3f}s; gpu_memcpy events {len(copies)}")
    print(f"{'name':<22}{'size':>9}{'count':>7}{'sum_s':>9}{'union_s':>9}{'in_span':>9}")
    for key, (n, s, iv) in sorted(by.items(), key=lambda kv: -kv[1][1])[:14]:
        u = union(list(iv)) / 1e6
        inside = [iv_ for iv_ in iv if iv_[0] >= kspan[0] - 1000 and iv_[1] <= kspan[1] + 1000]
        print(f"{key[0]:<22}{key[1]:>9}{n:>7}{s:>9.3f}{u:>9.3f}{len(inside):>9}")
    # copies only (no kernel running) inside the kernel span
    ki = [(e["ts"], e["ts"] + e["dur"]) for e in kernels]
    kidle = []  # kernel-idle intervals inside span
    cur = kspan[0]
    for s, e in sorted(ki):
        if s > cur:
            kidle.append((cur, s))
        cur = max(cur, e)
    if cur < kspan[1]:
        kidle.append((cur, kspan[1]))
    copy_only = 0.0
    for a, b in kidle:
        for s, e in [iv_ for c in copies for iv_ in [(c["ts"], c["ts"] + c["dur"])]]:
            lo, hi = max(a, s), min(b, e)
            if hi > lo:
                copy_only += hi - lo
    print(f"kernel-idle time inside span: {sum(b - a for a, b in kidle) / 1e6:.3f}s, of which covered by memcpys: {copy_only / 1e6:.3f}s")


if __name__ == "__main__":
    main(sys.argv[1])
