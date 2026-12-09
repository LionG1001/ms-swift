"""Summarize per-rank MUSA profiler activity without summing overlap twice."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def union_seconds(events):
    intervals = sorted((event["ts"], event["ts"] + event["dur"]) for event in events)
    total = 0.0
    left = right = None
    for start, end in intervals:
        if right is None:
            left, right = start, end
        elif start <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = start, end
    if right is not None:
        total += right - left
    return total / 1e6


def gpu_group(event):
    name = event["name"].lower()
    collective = event.get("args", {}).get("Collective name")
    if collective:
        return "collective:" + collective
    if "mccl" in name or "nccl" in name:
        return "collective:other"
    if event["cat"] in ("gpu_memcpy", "gpu_memset"):
        return "device_copy"
    if any(word in name for word in ("flash", "fmha", "attention")):
        return "attention"
    if any(word in name for word in ("gemm", "matmul", "blam")):
        return "gemm"
    if any(word in name for word in ("copy", "fill", "memset", "transpose", "cast")):
        return "layout_and_fill"
    if any(word in name for word in ("norm", "softmax", "rope", "rotary")):
        return "norm_softmax_rope"
    if any(word in name for word in ("adam", "multi_tensor")):
        return "optimizer"
    return "other"


def analyze(path):
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    timed = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    activity = [e for e in timed if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    span = (max(e["ts"] + e["dur"] for e in activity) - min(e["ts"] for e in activity)) / 1e6
    groups = defaultdict(list)
    for event in activity:
        groups[gpu_group(event)].append(event)
    union_s = union_seconds(activity)
    compute = [event for name, rows in groups.items() if not name.startswith("collective:") for event in rows]
    summary = {
        "file": path.name, "kernel_span_s": span, "gpu_active_union_s": union_s,
        "gpu_idle_in_span_s": span - union_s,
        "communication_without_other_gpu_activity_s": union_s - union_seconds(compute),
        "gpu_groups": {},
    }
    for group, rows in groups.items():
        others = [e for name, items in groups.items() if name != group for e in items]
        summary["gpu_groups"][group] = {
            "count": len(rows),
            "cumulative_s": sum(e["dur"] for e in rows) / 1e6,
            "excludes_other_gpu_activity_s": union_s - union_seconds(others),
        }
    top = Counter()
    for event in activity:
        top[event["name"]] += event["dur"] / 1e6
    summary["top_gpu_s"] = top.most_common(14)
    runtime_sync = defaultdict(list)
    for event in timed:
        if "Synchronize" in event["name"] and event.get("cat", "").endswith("_runtime"):
            runtime_sync[event["name"]].append(event)
    summary["runtime_sync"] = {
        name: {"count": len(rows), "total_s": sum(e["dur"] for e in rows) / 1e6}
        for name, rows in runtime_sync.items()
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(analyze(args.trace), ensure_ascii=False, indent=2)
    args.out.write_text(result, encoding="utf-8")
    print(result)
