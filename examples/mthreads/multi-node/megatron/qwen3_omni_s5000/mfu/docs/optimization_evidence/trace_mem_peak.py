"""What is alive at the accelerator memory peak of a torch.profiler trace with profile_memory=True.

Memory events are instant events named "[memory]" with args Bytes (+ alloc, - free)
and "Total Allocated". Without pointers we track a multiset of live sizes
(alloc adds, free removes the same size) and dump it at the peak, grouped by
size, with the count and total. Usage: python trace_mem_peak.py trace.json [top]
"""

import json
import sys
from collections import Counter


def main(path, top=25):
    ev = json.load(open(path, encoding="utf-8"))["traceEvents"]
    mem = [e for e in ev if e.get("name") == "[memory]" and "Bytes" in e.get("args", {})]
    # accelerator events: the Total Allocated trajectory far above host sizes (tens of GiB)
    acc = [e for e in mem if e["args"].get("Total Allocated", 0) > 8 << 30]
    if not acc:
        acc = mem
    acc.sort(key=lambda e: e["ts"])
    peak_ev = max(acc, key=lambda e: e["args"].get("Total Allocated", 0))
    peak_ts = peak_ev["ts"]
    print(f"memory events {len(mem)}, accelerator events {len(acc)}; peak Total Allocated {peak_ev['args']['Total Allocated'] / 2**30:.2f} GiB at +{(peak_ts - acc[0]['ts']) / 1e6:.2f}s")
    live = Counter()
    bytes_live = 0
    for e in acc:
        if e["ts"] > peak_ts:
            break
        b = int(e["args"]["Bytes"])
        if b > 0:
            live[b] += 1
            bytes_live += b
        elif b < 0:
            # remove one allocation of this size if present (frees can span merged blocks)
            if live[-b] > 0:
                live[-b] -= 1
                bytes_live += b
    rows = sorted(((size, c) for size, c in live.items() if c > 0), key=lambda x: -x[0] * x[1])
    print(f"live allocations at peak: {sum(c for _, c in rows)} blocks, {bytes_live / 2**30:.2f} GiB accounted")
    print(f"{'total GiB':>10} {'count':>6} {'each MiB':>10}")
    for size, c in rows[:top]:
        print(f"{size * c / 2**30:>10.2f} {c:>6} {size / 2**20:>10.1f}")
    # timeline of Total Allocated at coarse resolution
    print("--- Total Allocated over time (GiB, every ~0.5 s) ---")
    t0 = acc[0]["ts"]
    last = -1
    for e in acc:
        bucket = int((e["ts"] - t0) / 5e5)
        if bucket != last:
            last = bucket
            print(f"{(e['ts'] - t0) / 1e6:6.1f}s {e['args']['Total Allocated'] / 2**30:6.2f}", end=" | ")
    print()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25)
