"""What is the CPU doing while the GPU has no kernel running?

Finds kernel-idle intervals inside the step's kernel span, keeps those above a
threshold, and attributes them to the CPU-side ops / runtime calls that overlap
each gap. Usage: python trace_idle_attribution.py trace_rank0.json [min_ms]
"""

import json
import sys
from collections import defaultdict


def main(path, min_ms=0.3):
    events = json.load(open(path, encoding="utf-8"))["traceEvents"]
    x = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kernels = [e for e in x if e.get("cat") == "kernel"]
    copies = [e for e in x if e.get("cat") == "gpu_memcpy"]
    lo = min(e["ts"] for e in kernels)
    hi = max(e["ts"] + e["dur"] for e in kernels)
    busy = sorted([(e["ts"], e["ts"] + e["dur"]) for e in kernels + copies])
    gaps, cur = [], lo
    for s, e in busy:
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < hi:
        gaps.append((cur, hi))
    gaps = [(s, e) for s, e in gaps if (e - s) / 1e3 >= min_ms]
    idle = sum(e - s for s, e in gaps) / 1e6
    print(f"kernel+memcpy idle gaps >= {min_ms} ms: {len(gaps)}, total {idle:.3f}s")
    cpu = [e for e in x if e.get("cat") in ("cpu_op", "cuda_runtime", "cuda_driver", "runtime", "python_function") and e.get("tid") is not None]
    cpu.sort(key=lambda e: e["ts"])
    by_runtime = defaultdict(lambda: [0, 0.0])
    by_op = defaultdict(lambda: [0, 0.0])
    biggest = []
    for s, e in gaps:
        d = e - s
        biggest.append((d / 1e3, s))
        hit = False
        for c in cpu:
            if c["ts"] >= e:
                break
            if c["ts"] + c["dur"] > s:
                cat = c.get("cat")
                name = c["name"]
                if cat in ("cuda_runtime", "cuda_driver", "runtime") or "Synchronize" in name or "sync" in name.lower():
                    by_runtime[name][0] += 1
                    by_runtime[name][1] += d / 1e6
                    hit = True
                elif cat == "cpu_op":
                    by_op[name][0] += 1
                    by_op[name][1] += d / 1e6
    print("idle time attributed to overlapping runtime calls (count, seconds):")
    for k, (n, s) in sorted(by_runtime.items(), key=lambda kv: -kv[1][1])[:10]:
        print(f"  {k[:70]:<70} {n:5d} {s:7.3f}")
    print("idle time attributed to overlapping cpu ops (count, seconds):")
    for k, (n, s) in sorted(by_op.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {k[:70]:<70} {n:5d} {s:7.3f}")
    biggest.sort(reverse=True)
    print("largest gaps (ms, offset into step s):", [(round(d, 1), round((s - lo) / 1e6, 3)) for d, s in biggest[:10]])


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.3)
