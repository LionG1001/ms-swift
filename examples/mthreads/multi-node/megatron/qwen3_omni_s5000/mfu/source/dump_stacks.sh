#!/usr/bin/env bash
# Dump faulthandler stacks of the training ranks inside container $1.
# Only processes with LOCAL_RANK in their environment are signalled: torchrun's
# own command line also contains sft_main.py, it has no faulthandler registered,
# and its default SIGUSR1 action is to terminate (a pkill -f took a stalled trial
# down with exit 138 that way). Stacks land in the shared train.log; read only the
# lines appended after the signal.
set -euo pipefail
c=$1
docker exec "$c" bash -c '
for p in $(pgrep -f sft_main.py); do
    if tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -q "^LOCAL_RANK="; then
        kill -USR1 "$p" && echo "signalled rank pid $p"
    fi
done'
