"""GPU time attributed to the CPU op that launched each kernel.

Linkage in these traces: kernel.args['correlation'] == runtime event
(privateuse1_runtime/driver).args['correlation']; runtime.args['External id'] ==
cpu_op.args['External id'] (innermost op = the shortest one with that id).
Usage: python trace_cpu_op_owner.py trace.json [passes]
"""

import json
import sys
from collections import defaultdict


def main(path, passes=1):
    ev = json.load(open(path, encoding="utf-8"))["traceEvents"]
    corr2ext = {}
    ext2op = {}
    owners = defaultdict(lambda: [0, 0.0])
    kernels = 0
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        args = e.get("args", {})
        if cat in ("privateuse1_runtime", "privateuse1_driver", "cuda_runtime", "cuda_driver"):
            c = args.get("correlation")
            if c is not None:
                corr2ext[c] = args.get("External id")
        elif cat == "cpu_op":
            ext = args.get("External id")
            if ext is not None:
                prev = ext2op.get(ext)
                if prev is None or e["dur"] < prev[1]:
                    ext2op[ext] = (e["name"], e["dur"])
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels += 1
            ext = corr2ext.get(args.get("correlation"))
            name = ext2op.get(ext, ("(unknown)", 0))[0] if ext is not None else "(no correlation)"
            owners[name][0] += 1
            owners[name][1] += e["dur"] / 1e3
    total = sum(v[1] for v in owners.values())
    print(f"kernels {kernels}, GPU time {total / 1e3:.2f}s, passes={passes} (per pass = per layer-micro-batch)")
    print(f"{'GPU s':>7} {'ms/pass':>8} {'n':>6} {'n/pass':>7}  owner cpu op (innermost)")
    for name, (n, ms) in sorted(owners.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"{ms / 1e3:>7.2f} {ms / passes:>8.2f} {n:>6} {n / passes:>7.1f}  {name[:72]}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
