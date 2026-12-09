"""Group a trace's GPU kernels into categories and report time per category and per layer-pass.

Usage: python trace_kernel_groups.py trace_rankN.json [layers]
Categories let a pipeline stage be compared with the single-node reference trace
(GEMM / attention / token AllGather / ReduceScatter / permute / elementwise /
layernorm / copies / optimizer / other).
"""

import json
import re
import sys
from collections import defaultdict

RULES = [
    ("mccl AllGather", r"mcclKernel_AllGather"),
    ("mccl ReduceScatter", r"mcclKernel_ReduceScatter"),
    ("mccl other", r"mcclKernel"),
    ("flash attention", r"flash_atten"),
    ("GEMM", r"gemm"),
    ("permute/unpermute", r"permute|unpermute|scatter|gather_kernel|sort|segment"),
    ("LayerNorm", r"LayerNorm|RMSNorm|layernorm"),
    ("optimizer", r"multi_tensor_apply|adam|Adam"),
    ("elementwise (dnn)", r"musa::dnn::(binary|unary|reduce|pointwise|activation)"),
    ("conv (audio)", r"conv"),
    ("copy/memset", r"Memcpy|Memset|MemTransfer|copy_|Copy"),
]


def category(name):
    for label, pattern in RULES:
        if re.search(pattern, name):
            return label
    return "other"


def main(path, layers=1):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"]
          if e.get("ph") == "X" and e.get("dur", 0) > 0 and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    t0 = min(e["ts"] for e in ev)
    t1 = max(e["ts"] + e["dur"] for e in ev)
    span = (t1 - t0) / 1e6
    agg = defaultdict(lambda: [0, 0.0])
    for e in ev:
        c = category(e["name"])
        agg[c][0] += 1
        agg[c][1] += e["dur"] / 1e3
    total = sum(v[1] for v in agg.values()) / 1e3
    print(f"span {span:.2f}s, kernel time {total:.2f}s ({100 * total / span:.0f}% of span)")
    print(f"{'category':<22}{'time s':>8}{'per-layer ms':>14}{'count':>8}")
    for c, (n, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print(f"{c:<22}{ms / 1e3:>8.3f}{ms / layers:>14.1f}{n:>8}")
    idle = span - total
    print(f"{'(span - kernels)':<22}{idle:>8.3f}  <- launch gaps, waits, pipeline bubbles, CPU-side time")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
