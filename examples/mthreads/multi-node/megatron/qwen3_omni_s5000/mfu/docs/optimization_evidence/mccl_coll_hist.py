"""Aggregate MCCL COLL debug lines: by op, message size, communicator size.

Parses "MCCL INFO <Op>: opCount N sendbuff .. recvbuff .. count C datatype D
op .. root R comm 0x.. [nranks=K] stream .." lines and reports, per op and
communicator size, the number of calls, total bytes moved per rank (count ×
dtype size, as the per-call payload) and the largest messages. Usage:
python mccl_coll_hist.py <log> [top]
"""

import re
import sys
from collections import defaultdict

DTYPE = {0: 1, 1: 1, 2: 4, 3: 2, 4: 8, 5: 4, 6: 2, 7: 4, 8: 8, 9: 2}
PAT = re.compile(r"MCCL INFO (\w+): opCount (\d+) .*?count (\d+) datatype (\d+) op \d+ root \d+ comm 0x[0-9a-f]+ \[nranks=(\d+)\]")


def main(path, top=25):
    agg = defaultdict(lambda: [0, 0])
    for line in open(path, encoding="utf-8", errors="replace"):
        m = PAT.search(line)
        if not m:
            continue
        op, _, count, dt, nranks = m.groups()
        nbytes = int(count) * DTYPE.get(int(dt), 4)
        key = (op, f"{nbytes / 1e6:.1f}MB", f"nranks={nranks}")
        agg[key][0] += 1
        agg[key][1] += nbytes
    rows = sorted(agg.items(), key=lambda kv: -kv[1][1])
    print(f"{'op':<14}{'msg':>10} {'group':>10}{'calls':>7}{'GB total':>10}")
    for (op, size, grp), (calls, total) in rows[:top]:
        print(f"{op:<14}{size:>10} {grp:>10}{calls:>7}{total / 1e9:>10.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25)
