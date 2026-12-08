#!/bin/bash
# Cleanup of our training containers and a port-availability scan; run on every node before a
# multi-node launch. r241 failed because MASTER_PORT 30241 was taken on one of the four nodes
# ("Address already in use" from swift's argument parsing) while the other nodes waited.
# Usage: bash fleet_cleanup_ports.sh [port ...]   (default candidates listed below)
for c in $(docker ps -q --filter name=musa-sft); do docker kill "$c" >/dev/null 2>&1; done
sleep 2
echo "host=$(hostname -s) ours=$(docker ps --format '{{.Names}}' | grep -c musa-sft) idle_gpus=$(mthreads-gmi -q -d MEMORY 2>/dev/null | grep -c 'Used  *: *0MiB')"
ports=("$@")
if [[ ${#ports[@]} -eq 0 ]]; then
  ports=(30241 30341 30441 30541 30641 30741 30841 30941)
fi
# The TCP p2p mesh listens on MASTER_PORT+200+2*local_rank (+1 for a second peer, +100 per
# retry), so the first twenty ports above +200 of a candidate have to be free too.
for p in "${ports[@]}"; do
  listening=$(ss -ltn 2>/dev/null | awk '{print $4}')
  base_used=$(echo "$listening" | grep -cE ":$p\$")
  window=0
  for w in $(seq $((p + 200)) $((p + 219))); do
    window=$((window + $(echo "$listening" | grep -cE ":$w\$")))
  done
  echo "  port $p base_used=$base_used mesh_window_used=$window"
done
