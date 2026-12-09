"""GEMM kernel histogram of a trace: how many launches per kernel shape per step.

A true grouped GEMM runs one (or a few) kernels per expert layer; a per-expert
loop shows up as dozens of same-shape launches per layer. Usage:
python trace_gemm_hist.py trace_rank0.json
"""

import json
import sys
from collections import defaultdict


def main(path):
    events = json.load(open(path, encoding="utf-8"))["traceEvents"]
    gemms = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel" and "gemm" in e["name"].lower()]
    by = defaultdict(lambda: [0, 0.0, defaultdict(int)])
    for e in gemms:
        key = e["name"].split("(")[0][:70]
        by[key][0] += 1
        by[key][1] += e["dur"] / 1e3
        by[key][2][e.get("args", {}).get("grid", [None])[0] if isinstance(e.get("args", {}).get("grid"), list) else e.get("args", {}).get("grid")] += 1
    total = sum(v[1] for v in by.values())
    print(f"GEMM kernels: {len(gemms)}, total {total / 1e3:.3f}s")
    print(f"{'kernel':<72}{'count':>7}{'total_ms':>10}{'avg_us':>8}  per-step/48layers")
    for k, (n, ms, grids) in sorted(by.items(), key=lambda kv: -kv[1][1])[:16]:
        print(f"{k:<72}{n:>7}{ms:>10.1f}{ms * 1e3 / n:>8.0f}  {n / 48:6.1f}  grids={dict(list(grids.items())[:3])}")
    # launches per layer estimate: total kernels / 48 layers
    print(f"all GEMM launches per decoder layer (fwd+bwd+recompute): {len(gemms) / 48:.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
