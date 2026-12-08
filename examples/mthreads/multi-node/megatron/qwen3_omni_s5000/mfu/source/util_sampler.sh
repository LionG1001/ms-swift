#!/bin/bash
# Sample every GPU's compute utilisation once a second for N seconds, one line per sample:
#   <epoch> u0 u1 u2 u3 u4 u5 u6 u7
# Run detached on every node of a multi-node run (setsid nohup) and average per node over the
# window of the steady steps: the node with the highest mean is the pipeline's bottleneck stage,
# the others are waiting for it. One instant is not enough (r243: 0% on four cards of one node
# while the other four ran).
# Usage: setsid nohup bash util_sampler.sh 480 /tmp/util_r244.txt >/dev/null 2>&1 &
secs="${1:-480}"
out="${2:-/tmp/util.txt}"
interval="${3:-1}"
mthreads-gmi 2>/dev/null | grep -E "^[0-9]+ " | awk -F'|' '{print $3}' | awk '{print $1}' >/dev/null || exit 2
: > "$out"
end=$(( $(date +%s) + secs ))
while [ "$(date +%s)" -lt "$end" ]; do
  vals=$(mthreads-gmi 2>/dev/null | grep -E "^[0-9]+ " | awk -F'|' '{print $3}' | awk '{print $1}' | head -8 | tr '\n' ' ')
  [ -n "$vals" ] && echo "$(date +%s) $vals" >> "$out"
  sleep "$interval"
done
echo "host=$(hostname -s) samples=$(wc -l < "$out")" >> "$out"
