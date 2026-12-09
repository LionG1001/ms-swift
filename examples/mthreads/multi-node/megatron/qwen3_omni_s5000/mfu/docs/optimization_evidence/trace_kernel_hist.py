"""Full kernel-name histogram with first/last occurrence inside the step.

Helps tell one-off phases (audio tower at the start, optimizer at the end) from
per-layer work that spans the whole step. Usage: python trace_kernel_hist.py trace_rank0.json
"""

import json
import re
import sys
from collections import Counter


def short(name):
    name = re.sub(r"<.*", "", name)
    name = re.sub(r"\(.*", "", name)
    return name[:96]


def main(path):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"]
          if e.get("ph") == "X" and e.get("dur", 0) > 0 and e.get("cat") == "kernel"]
    t0 = min(e["ts"] for e in ev)
    total = Counter()
    count = Counter()
    first, last = {}, {}
    for e in ev:
        n = short(e["name"])
        total[n] += e["dur"] / 1e3
        count[n] += 1
        first[n] = min(first.get(n, 1e18), (e["ts"] - t0) / 1e6)
        last[n] = max(last.get(n, 0), (e["ts"] - t0) / 1e6)
    print(f"{'ms':>7} {'x':>5} {'first_s':>7} {'last_s':>7}  kernel")
    for n, ms in total.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 40):
        print(f"{ms:7.1f} {count[n]:5d} {first[n]:7.3f} {last[n]:7.3f}  {n}")


if __name__ == "__main__":
    main(sys.argv[1])
