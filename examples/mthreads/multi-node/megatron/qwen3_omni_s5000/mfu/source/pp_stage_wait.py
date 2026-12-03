#!/usr/bin/env python3
"""Per-stage pipeline wait times from a QWEN_GLOO_DEBUG=1 PP2 trial.

usage: pp_stage_wait.py <trial_dir> [rank0 rank1]  (default ranks 0 and 8)
Reads train.node0.log / train.node1.log, takes the last 60% of "done tcp irecv" events
(steady state) and prints median/mean/p90 of the receive wait per stage:
  stage 0 waits for the backward grads from stage 1  -> large = stage 1 is the bottleneck
  stage 1 waits for the forward activations from stage 0 -> large = stage 0 is the bottleneck
"""
import glob
import re
import statistics
import sys
from datetime import datetime


def load(path, rank):
    ev = []
    pat = re.compile(r"r%d (\d\d:\d\d:\d\d)\] (posted|done) (tcp i(?:send|recv))(.*?)(?: wait=([0-9.]+)ms)?$" % rank)
    for line in open(path, errors="replace"):
        m = pat.search(line.rstrip("\r\n"))
        if m:
            ev.append((m.group(2), m.group(3), m.group(4)[:50], float(m.group(5)) if m.group(5) else None))
    return ev


trial = sys.argv[1]
r0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
r1 = int(sys.argv[3]) if len(sys.argv) > 3 else 8
for label, pattern, rank in (("stage0 rank%d (first stage)" % r0, "train.node0.log", r0), ("stage1 rank%d (last stage)" % r1, "train.node1.log", r1)):
    files = glob.glob("%s/project/logs/*/%s" % (trial, pattern))
    if not files:
        print("no log for", label)
        continue
    ev = load(files[0], rank)
    done = [e for e in ev if e[0] == "done"]
    tail = done[int(len(done) * 0.4):]
    print(label, "events", len(done))
    for op in ("tcp irecv", "tcp isend"):
        w = [e[3] for e in tail if e[1] == op]
        if w:
            print("  %-9s n=%4d median=%6.0f ms mean=%6.0f ms p90=%6.0f ms  (%s)" % (
                op, len(w), statistics.median(w), statistics.mean(w), sorted(w)[int(0.9 * len(w))], tail[-1][2]))
