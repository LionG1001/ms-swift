#!/usr/bin/env bash
# Print one line per staged trial on this host: variant, exit code or PID, the
# number of logged optimizer steps and the latest metrics record. Then list the
# live musa-sft containers.
root=/mnt/his_test/shanzhiyu/qwen_omni_repro_20261201
cd "$root/trials" 2>/dev/null || exit 0
for d in */; do
    t=${d%/}
    [ -f "$t/trial.env" ] || continue
    v=$(grep '^variant=' "$t/trial.env" | cut -d= -f2)
    if [ -f "$t/node0.exit" ]; then st="exit=$(cat "$t/node0.exit")"; else st="pid=$(cat "$t/node0.pid" 2>/dev/null)"; fi
    log=$(ls "$t"/project/results/*/metrics_steps.jsonl 2>/dev/null | head -1)
    n=0; last=""
    if [ -n "$log" ]; then
        n=$(wc -l < "$log")
        last=$(tail -1 "$log" | python3 -c 'import sys,json; r=json.loads(sys.stdin.readline()); print(f"step={r[\"step\"]} t={r[\"step_time_s\"]:.3f}s mfu={r[\"mfu_pct\"]:.2f}% peak={r[\"peak_alloc_gib\"]:.2f}GiB")' 2>/dev/null)
    fi
    printf '%-36s %-16s %-10s steps=%-2s %s\n' "$t" "$v" "$st" "$n" "$last"
done
docker ps --filter name=musa-sft --format '{{.Names}} {{.Status}}'
