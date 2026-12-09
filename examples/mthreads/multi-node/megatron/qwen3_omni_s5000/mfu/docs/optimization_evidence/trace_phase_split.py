"""Split a rank-0 trace by phase along the step timeline.

The audio tower runs once at the start of a step, before the first decoder
layer's MoE All-Gather. Everything between the first kernel and that first
All-Gather is attributed to the audio tower (+ embeddings); the rest to the
decoder/optimizer. For each phase: GPU busy time, top kernels by total time.
Usage: python trace_phase_split.py trace_rank0.json
"""

import json
import sys
from collections import Counter, defaultdict


def union(iv):
    iv.sort(); tot = 0.0; cs = ce = None
    for s, e in iv:
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: tot += ce - cs; cs, ce = s, e
    return tot + (ce - cs) if cs is not None else 0.0


def main(path):
    ev = [e for e in json.load(open(path, encoding="utf-8"))["traceEvents"]
          if e.get("ph") == "X" and e.get("dur", 0) > 0 and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    t0 = min(e["ts"] for e in ev)
    ag = [e for e in ev if "mcclKernel_AllGather" in e["name"]]
    t_audio_end = min(e["ts"] for e in ag) if ag else t0
    phases = {"audio_tower_before_first_allgather": [], "rest_of_step": []}
    for e in ev:
        phases["audio_tower_before_first_allgather" if e["ts"] < t_audio_end else "rest_of_step"].append(e)
    print(f"step kernel span {(max(e['ts'] + e['dur'] for e in ev) - t0) / 1e6:.3f}s; first All-Gather at +{(t_audio_end - t0) / 1e6:.3f}s")
    for name, rows in phases.items():
        busy = union([(e["ts"], e["ts"] + e["dur"]) for e in rows]) / 1e6
        tot = sum(e["dur"] for e in rows) / 1e6
        print(f"\n== {name}: {len(rows)} events, busy(union) {busy:.3f}s, cumulative {tot:.3f}s ==")
        top = Counter()
        cnt = Counter()
        for e in rows:
            key = e["name"].split("(")[0].split("<")[0][:80]
            top[key] += e["dur"] / 1e3
            cnt[key] += 1
        for k, ms in top.most_common(18):
            print(f"  {ms:8.1f} ms  x{cnt[k]:5d}  {k}")


if __name__ == "__main__":
    main(sys.argv[1])
