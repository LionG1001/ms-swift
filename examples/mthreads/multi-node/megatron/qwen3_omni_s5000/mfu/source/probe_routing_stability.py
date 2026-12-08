"""Is the routing stable across micro-batches on this fixture? (decides whether m_splits can be reused)

The fixture is one synthetic utterance repeated 192 times, so every micro-batch sees the same
audio + prompt and the router should produce nearly the same per-expert counts every time. If so,
the dispatcher can read tokens_per_expert once per layer per STEP (on the first micro-batch) and
reuse that list for the other 63 micro-batches: no host sync on 63/64 of the calls, and the GEMM
still runs at the exact size (no capacity padding, so no bandwidth cost).

This reuses the QWEN_RANK_LOAD hook already in qwen_opt_permute_reuse.py: it prints each rank's
avg pairs per call. What matters here is the VARIANCE, not the mean, so this probe drives the
real router offline is expensive; instead it reads the already-archived per-step imbalance from a
run and, more directly, re-runs the real dispatcher in-process on the fixture with the counts
dumped to a file, then reports per-layer coefficient of variation across micro-batches.
"""
import json
import os
import sys

# Variant A (cheap, no GPU): parse QWEN_DISP_STATS lines from an archived run. The line prints
# count_max_over_mean per 64 calls; if routing were unstable across micro-batches this ratio would
# fluctuate call to call, but it is a max over the window, so it is not decisive. Kept as context.
path = sys.argv[1] if len(sys.argv) > 1 else None
if path and os.path.exists(path):
    vals = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if "QWEN_DISP_STATS" in line:
            try:
                vals.append(float(line.split("count_max_over_mean=")[1].split()[0]))
            except Exception:  # noqa: BLE001
                pass
    if vals:
        print(f"{len(vals)} windows; count_max_over_mean min {min(vals):.2f} max {max(vals):.2f} "
              f"(window max over 64 calls; stable if the spread is small)")

# Variant B (decisive, needs the real run): the patched dispatcher in r226 writes
# /tmp/counts.rank<R>.jsonl with one line per call: {"layer": id, "step": k, "counts": [...]}.
# This compares consecutive calls of the same layer within a step.
dump = sys.argv[2] if len(sys.argv) > 2 else "/tmp/counts.rank0.jsonl"
if os.path.exists(dump):
    import statistics
    by_layer = {}
    for line in open(dump):
        try:
            d = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        by_layer.setdefault(d["layer"], []).append(d["counts"])
    print(f"\nlayers seen: {len(by_layer)}")
    cvs = []
    for lid, calls in sorted(by_layer.items())[:6]:
        if len(calls) < 3:
            continue
        n = len(calls[0])
        per_expert_cv = []
        for e in range(n):
            xs = [c[e] for c in calls]
            m = statistics.mean(xs)
            if m > 0:
                per_expert_cv.append(statistics.pstdev(xs) / m)
        cv = statistics.mean(per_expert_cv) if per_expert_cv else 0.0
        cvs.append(cv)
        tot = [sum(c) for c in calls]
        print(f"  layer {lid}: {len(calls)} calls, per-expert CV {cv:.3f}, total pairs "
              f"min {min(tot)} max {max(tot)} (spread {100 * (max(tot) - min(tot)) / min(tot):.1f}%)")
    if cvs:
        print(f"\nmean per-expert CV across layers: {statistics.mean(cvs):.3f} "
              f"-> {'m_splits REUSABLE' if statistics.mean(cvs) < 0.05 else 'NOT stable enough to reuse'}")
else:
    print(f"\n(no dump at {dump}; run with QWEN_COUNTS_DUMP=1 to produce it)")
