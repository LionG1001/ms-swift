"""Measure exposed GPU MCCL activity on the paired Qwen step-4 trace."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import runpy


def analyze(trace):
    tools = runpy.run_path(Path(__file__).with_name("trace_rollup.py"))
    union = tools["union_seconds"]
    with gzip.open(trace, "rt") as stream:
        data = json.load(stream)
    assert data["distributedInfo"]["rank"] == 0
    activity = [
        event for event in data["traceEvents"]
        if event.get("ph") == "X" and event.get("dur", 0) > 0
        and event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    all_time = union(activity)
    groups = defaultdict(list)
    collective = []
    compute = []
    for event in activity:
        args = event.get("args", {})
        name = args.get("Collective name")
        if name or "mccl" in event["name"].lower():
            collective.append(event)
            groups[(args.get("Process Group Description", ""), name or "other")].append(event)
        else:
            compute.append(event)
    breakdown = []
    for (group, op), subset in groups.items():
        indices = {id(event) for event in subset}
        remainder = [event for event in activity if id(event) not in indices]
        breakdown.append({"group": group, "op": op, "calls": len(subset),
                          "union_s": union(subset), "exclusive_s": all_time - union(remainder)})
    with gzip.open(trace, "rb") as stream:
        raw_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "rank": 0,
        "device_window_s": (max(event["ts"] + event["dur"] for event in activity)
                            - min(event["ts"] for event in activity)) / 1e6,
        "all_activity_union_s": all_time,
        "mccl_union_s": union(collective),
        "mccl_exposed_s": all_time - union(compute),
        "collectives": sorted(breakdown, key=lambda x: -x["exclusive_s"]),
        "uncompressed_sha256": raw_sha,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.trace), indent=2) + "\n")
