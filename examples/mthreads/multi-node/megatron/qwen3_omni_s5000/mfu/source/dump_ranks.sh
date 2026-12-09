#!/bin/bash
# Thread stacks of the training WORKERS of a running (or hung) container, through the faulthandler
# that QWEN_FAULTHANDLER=1 arms on SIGUSR1. Run on the node.
#   Usage: bash dump_ranks.sh [container-name-substring] [max frames per rank]
# Only the worker processes get the signal (comm == python and sft_main on the command line). The
# torchrun launcher has sft_main.py on its command line too but no handler: r236 and r257 were
# both killed by a pkill that matched it (exit 138). The dump goes to the trial directory on the
# NFS (QWEN_FAULTHANDLER_DIR), so it survives the container.
C=$(docker ps --format '{{.Names}}' | grep -e "${1:-musa-sft}" | head -n 1)
[ -z "$C" ] && { echo "no container"; exit 1; }
docker exec "$C" bash -c '
armed=0; signalled=0
for p in $(pgrep -f sft_main.py); do
  [ "$(cat /proc/$p/comm 2>/dev/null)" = "python" ] || continue
  armed=$((armed + 1))
  if [ -e "/proc/$p/environ" ] && tr "\0" "\n" < /proc/$p/environ | grep -q "^QWEN_FAULTHANDLER=1"; then
    kill -USR1 "$p" && signalled=$((signalled + 1))
  fi
done
echo "workers=$armed signalled=$signalled (only workers with QWEN_FAULTHANDLER=1 in their environment)"
sleep 3'
DIR=$(docker exec "$C" bash -c 'tr "\0" "\n" < /proc/$(pgrep -f sft_main.py | head -n 1)/environ 2>/dev/null | grep "^QWEN_FAULTHANDLER_DIR=" | cut -d= -f2')
[ -z "$DIR" ] && DIR=/tmp
echo "dump dir: $DIR"
N=${2:-12}
docker exec "$C" bash -c "ls $DIR/faulthandler.rank*.log 2>/dev/null | wc -l"
for r in $(docker exec "$C" bash -c "ls $DIR/faulthandler.rank*.log 2>/dev/null | sed 's/.*rank//; s/.log//' | sort -n | head -n 16"); do
  echo "===== rank $r"
  docker exec "$C" bash -c "grep -a -c 'Thread 0x' $DIR/faulthandler.rank$r.log; grep -a -n -B1 -A${N} 'Current thread' $DIR/faulthandler.rank$r.log | grep -e 'File' | grep -v -e 'threading.py' -e 'torch/autograd' | head -n ${N} | cut -c1-210"
done
