"""MFU of a two-node trial straight from its training log, on the agreed convention.

    MFU = global_batch x 250.64 TFLOP / (steady_step_s x nnodes x 8 x 460 TFLOP/s)

Reads the `[s5000_metrics] step=N time=Xs` lines, which are written on every step, so it also
works for runs that were killed before the end-of-training metrics files exist (summarize.py
needs those files and reports "no metrics" for them). global_batch and nnodes come from
trial.env. Two windows are printed so short runs stay comparable with 10-step ones:

    steady   steps >= 2   (step 1 carries warm-up and is never steady)
    report   steps 6-10   (the delivery-report convention; only when the run reached step 10)

The MFU field the callback prints on those same lines is NOT this number: it leaves out the
micro-batches and reads 0.66% on the 82.5 s runs. Always take the step time from the line and
apply the formula here.

Usage: python mfu_from_log.py <trial_dir> [<trial_dir> ...]
"""
import json
import re
import statistics
import sys
from pathlib import Path

MODEL_FLOPS = 3 * 83.55e12      # forward 83.55 TFLOP per 8192-token sequence, x3 for fwd+bwd
PEAK = 460e12                  # datasheet bf16 TFLOP/s per S5000, the agreed denominator
RANKS_PER_NODE = 8
STEP_RE = re.compile(r"\[s5000_metrics\] step=(\d+) time=([0-9.]+)s")


def load(trial: Path) -> dict:
    env = {}
    env_file = trial / "trial.env"
    if env_file.exists():
        env = dict(line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line)
    logs = sorted(trial.glob("project/logs/*/train.node0.log"))
    if not logs:
        raise FileNotFoundError(f"no train.node0.log under {trial}")
    steps = {}
    for line in logs[-1].read_text(errors="replace").splitlines():
        m = STEP_RE.search(line)
        if m:
            steps[int(m.group(1))] = float(m.group(2))     # last line per step wins
    if not steps:
        raise FileNotFoundError(f"no s5000_metrics step lines in {logs[-1]}")
    seqs = int(env["global_batch"])
    world = int(env["nnodes"]) * RANKS_PER_NODE
    seq_len = int(env.get("seq_len", 8192) or 8192)

    def window(lo, hi):
        return [t for s, t in sorted(steps.items()) if lo <= s <= hi]

    steady = window(2, 10 ** 6)
    report = window(6, 10)
    mfu = lambda ts: 100 * seqs * MODEL_FLOPS / (statistics.mean(ts) * world * PEAK) if ts else float("nan")
    return {
        "trial": trial.name, "variant": env.get("variant", "?"), "steps": sorted(steps),
        "times": [steps[s] for s in sorted(steps)],
        "steady_mean": statistics.mean(steady) if steady else float("nan"), "steady_mfu": mfu(steady),
        "report_mean": statistics.mean(report) if len(report) == 5 else float("nan"), "report_mfu": mfu(report) if len(report) == 5 else float("nan"),
        "tok_s": seqs * seq_len / statistics.mean(steady) if steady else float("nan"),
        "seqs": seqs, "world": world,
    }


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    head = f"{'trial':<26}{'variant':<16}{'steps':>5}  {'steady s':>8}{'MFU %':>7}  {'6-10 s':>8}{'MFU %':>7}  {'tok/s':>7}  step times (s)"
    print(head)
    print("-" * len(head))
    for arg in argv[1:]:
        try:
            r = load(Path(arg))
        except (FileNotFoundError, KeyError) as exc:
            print(f"{Path(arg).name:<26}  unusable: {exc}")
            continue
        print(f"{r['trial']:<26}{r['variant']:<16}{len(r['steps']):>5}  {r['steady_mean']:>8.2f}{r['steady_mfu']:>7.2f}  "
              f"{r['report_mean']:>8.2f}{r['report_mfu']:>7.2f}  {r['tok_s']:>7.0f}  "
              + " ".join(f"{t:.1f}" for t in r["times"]))
    print(f"\nMFU = {r['seqs']} x {MODEL_FLOPS / 1e12:.2f} TFLOP / (step_s x {r['world']} x {PEAK / 1e12:.0f} TFLOP/s); "
          "steady = steps >= 2, report = steps 6-10 (blank when the run did not reach step 10)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
