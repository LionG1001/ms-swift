"""Summarize reproduction trials with the 11/27 measurement convention.

For each trial directory (a local copy of trials/<trial>/): read every
metrics_rank*.json, take the slowest rank per step, average steps 6-10, and
compute tokens/s and effective MFU from the per-sequence model FLOPs recorded
in metrics_steps.jsonl (250.64 TFLOP per 8192-token sequence, 460 TFLOP/s per
S5000). Loss and grad norm come from logging.jsonl. Reference values are the
11/27 worker35029 trials in 项目共享/20261127/optimization_evidence.

Usage: python summarize.py <trial_dir> [<trial_dir> ...]
"""

import json
import statistics
import sys
from pathlib import Path

PEAK_TFLOPS = 460e12
WINDOW = (6, 10)
REFERENCE = {  # variant -> (steady step seconds, effective MFU %) on worker35029, 11/27
    "nooverlap": ((4.195, 4.198), 12.99),
    "fusedperm_param": ((3.626, 3.623), 15.04),
}


def load(trial_dir: Path) -> dict:
    rank_files = sorted(trial_dir.glob("project/results/*/metrics_rank*.json"))
    per_step = {}
    for path in rank_files:
        for record in json.loads(path.read_text(encoding="utf-8")):
            per_step.setdefault(record["step"], []).append(record)
    if not per_step:
        raise StopIteration  # crashed before any per-rank metrics were written
    steps = sorted(per_step)
    slowest = [max(record["step_time_s"] for record in per_step[step]) for step in steps]
    steps_jsonl = next(trial_dir.glob("project/results/*/metrics_steps.jsonl"))
    first = json.loads(steps_jsonl.open(encoding="utf-8").readline())
    model_flops, seq_len = first["model_flops"], first["seq_len"]
    env = dict(
        line.split("=", 1) for line in (trial_dir / "trial.env").read_text().splitlines() if "=" in line
    )
    exit_file = trial_dir / "node0.exit"
    window = [time for step, time in zip(steps, slowest) if WINDOW[0] <= step <= WINDOW[1]]
    steady = statistics.mean(window) if window else float("nan")
    records = [record for step in per_step for record in per_step[step]]
    logging_file = next(trial_dir.glob("project/outputs/*/logging.jsonl"))
    logged = [json.loads(line) for line in logging_file.open(encoding="utf-8") if line.startswith('{"loss"')]
    # Pipeline-parallel trials: sequences per step = global batch, world = nnodes x 8,
    # only rank 0 writes metrics (step time is global), so the MFU numerator is the
    # whole batch's FLOPs over all cards. Single-node trials: one sequence per rank.
    if "global_batch" in env and "nnodes" in env:
        seqs, world = int(env["global_batch"]), int(env["nnodes"]) * 8
    else:
        seqs, world = len(rank_files), len(rank_files)
    return {
        "trial": trial_dir.name,
        "variant": env.get("variant", "?"),
        "host": env.get("host", "?"),
        "exit": exit_file.read_text().strip() if exit_file.exists() else "running",
        "ranks": len(rank_files),
        "steps": len(steps),
        "steady_s": steady,
        "window_min_s": min(window) if window else float("nan"),
        "window_max_s": max(window) if window else float("nan"),
        "mfu_pct": 100 * seqs * model_flops / (steady * world * PEAK_TFLOPS),
        "tokens_per_s": seqs * seq_len / steady,
        "peak_alloc_gib": max(record["peak_alloc_gib"] for record in records),
        "peak_reserved_gib": max(record.get("peak_reserved_gib") or 0 for record in records),
        "gmi_max_mib": max(record.get("gmi_used_mib_max") or 0 for record in records),
        "loss": [(item["iteration"], item["loss"], item["grad_norm"]) for item in logged],
        "slowest": slowest,
    }


def main() -> int:
    rows = []
    for arg in sys.argv[1:]:
        try:
            rows.append(load(Path(arg)))
        except StopIteration:  # crashed before writing metrics (OOM at step 1-2, arg error, ...)
            trial = Path(arg)
            env = dict(line.split("=", 1) for line in (trial / "trial.env").read_text().splitlines() if "=" in line) if (trial / "trial.env").exists() else {}
            exit_file = trial / "node0.exit"
            print(f"{trial.name:<44}{env.get('variant', '?'):<17}{env.get('host', '?'):<13}  no metrics (exit {exit_file.read_text().strip() if exit_file.exists() else 'running'})")
    header = f"{'trial':<34}{'variant':<17}{'host':<13}{'exit':<7}{'steps':<6}{'steady s':>9}{'MFU %':>7}{'tok/s':>8}{'alloc/res GiB':>15}{'gmi MiB':>9}  ref steady / MFU"
    print(header)
    print("-" * len(header))
    for row in rows:
        ref = REFERENCE.get(row["variant"])
        ref_text = f"{ref[0][0]:.3f},{ref[0][1]:.3f} / {ref[1]:.2f}%" if ref else "-"
        print(
            f"{row['trial']:<34}{row['variant']:<17}{row['host']:<13}{row['exit']:<7}{row['steps']:<6}"
            f"{row['steady_s']:>9.3f}{row['mfu_pct']:>7.2f}{row['tokens_per_s']:>8.0f}"
            f"{row['peak_alloc_gib']:>7.2f}/{row['peak_reserved_gib']:<7.2f}{row['gmi_max_mib']:>9.0f}  {ref_text}"
        )
        if ref and row["steady_s"] == row["steady_s"]:
            delta = 100 * (row["steady_s"] / ref[0][0] - 1)
            print(f"{'':<34}  window {row['window_min_s']:.3f}-{row['window_max_s']:.3f} s; vs reference {delta:+.1f}% step time")
        if row["loss"]:
            first, last = row["loss"][0], row["loss"][-1]
            print(f"{'':<34}  loss {first[1]:.5f}->{last[1]:.5f}  grad_norm {first[2]:.3f}->{last[2]:.3f}  ({len(row['loss'])} logged steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
