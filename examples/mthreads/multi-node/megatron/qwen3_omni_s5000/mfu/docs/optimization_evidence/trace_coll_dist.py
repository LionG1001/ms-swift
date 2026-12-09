"""Distribution of MCCL AllGather / ReduceScatter kernel durations in a trace.

Compare a pipeline stage with the single-node reference: a collective kernel's
duration includes the wait for the slowest rank, so a heavy tail means the EP
group is skewed when the collective starts. Usage: python trace_coll_dist.py trace.json [label]
"""

import json
import sys
from collections import defaultdict


def main(path, label=""):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel" and "mcclKernel" in e["name"]]
    groups = defaultdict(list)
    for e in ev:
        groups[e["name"]].append(e["dur"] / 1e3)
    print(f"== {label or path}")
    for name, d in sorted(groups.items(), key=lambda kv: -sum(kv[1])):
        d.sort()
        big = [x for x in d if x >= 0.6]
        q = lambda arr, p: arr[int(p * (len(arr) - 1))] if arr else float("nan")
        print(f"{name[11:52]:<42} n={len(d):5d} total={sum(d) / 1e3:6.2f}s median={q(d, 0.5):6.2f} p90={q(d, 0.9):6.2f} p99={q(d, 0.99):6.2f} max={d[-1]:7.1f}"
              f" | big(>=0.6ms): n={len(big):5d} median={q(big, 0.5):5.2f} p90={q(big, 0.9):5.2f} p99={q(big, 0.99):6.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
