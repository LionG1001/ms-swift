"""Who issues the device-to-device copies in a trace, and how big are they?

Groups gpu_memcpy DtoD events by size and by the CPU-side op that launched them
(same correlation / External id), so a copy storm can be attributed.
Usage: python trace_memcpy_sources.py trace_rank0.json
"""

import json
import sys
from collections import defaultdict


def main(path):
    data = json.load(open(path, encoding="utf-8"))
    events = data["traceEvents"]
    copies = [e for e in events if e.get("ph") == "X" and e.get("cat") == "gpu_memcpy" and "DtoD" in e.get("name", "")]
    by_size = defaultdict(lambda: [0, 0.0])
    corr = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "cuda_runtime", "cuda_driver", "runtime"):
            corr.setdefault(e.get("args", {}).get("correlation") or e.get("args", {}).get("External id"), e["name"])
    by_op = defaultdict(lambda: [0, 0.0])
    total = 0.0
    for c in copies:
        dur = c["dur"] / 1e3
        nbytes = c.get("args", {}).get("bytes", 0)
        size_key = f"{nbytes / 1e6:.0f}MB" if nbytes else "?"
        by_size[size_key][0] += 1
        by_size[size_key][1] += dur
        total += dur
        op = corr.get(c.get("args", {}).get("correlation") or c.get("args", {}).get("External id"), "?")
        by_op[op][0] += 1
        by_op[op][1] += dur
    print(f"DtoD copies: {len(copies)} events, {total:.3f} s")
    print("by size (count, seconds):")
    for k, (n, s) in sorted(by_size.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {k:>8}: {n:5d}  {s:.3f}")
    print("by launching CPU op (count, seconds):")
    for k, (n, s) in sorted(by_op.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {k[:60]:<60}: {n:5d}  {s:.3f}")
    longest = sorted(copies, key=lambda c: -c["dur"])[:8]
    print("longest single copies:")
    for c in longest:
        print(f"  {c['dur'] / 1e3:.3f}s {c.get('args', {}).get('bytes', 0) / 1e6:.0f}MB {c['name']}")


if __name__ == "__main__":
    main(sys.argv[1])
