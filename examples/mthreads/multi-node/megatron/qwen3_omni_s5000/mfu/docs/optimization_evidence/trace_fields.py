"""Print the linkage fields of a torch profiler trace (cats, kernel args, ac2g arrows)."""
import glob
import json
import sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else glob.glob(sys.argv[0])  # not used
ev = json.load(open(glob.glob(path)[0] if "*" in path else path, encoding="utf-8"))["traceEvents"]
print(Counter(e.get("cat") for e in ev if e.get("ph") == "X").most_common(12))
for cat in ("kernel", "cpu_op", "ac2g", "privateuse1_runtime"):
    s = [e for e in ev if e.get("ph") == "X" and e.get("cat") == cat][:1]
    if s:
        e = s[0]
        print(cat, "->", {k: v for k, v in e.items() if k != "args"}, "args:", e.get("args"))
