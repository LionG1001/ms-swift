"""Compare aligned SFT timing and numerical logs without a GPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def unique_file(root, name):
    path, = root.rglob(name)
    return path


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect(root, first, last, force_rank0=False):
    config = dict(line.split("=", 1) for line in (root / "trial.env").read_text().splitlines())
    assert (root / "node0.exit").read_text().strip() == "0", root
    assert config["profile"] == "0", root
    metrics = json_lines(unique_file(root, "metrics_steps.jsonl"))
    steps = list(range(1, int(config["steps"]) + 1))
    assert [m["step"] for m in metrics] == steps, root
    history = json_lines(unique_file(root, "logging.jsonl"))
    if config["model"] == "glm":
        history = [x for x in history[-1]["log_history"] if "loss" in x]
        loss = {x["step"]: (x["loss"], x["grad_norm"]) for x in history}
        numerator = 257.744552
    else:
        loss = {
            int(x["iteration"].split("/")[0]): (x["loss"], x["grad_norm"])
            for x in history if "iteration" in x and "loss" in x
        }
        numerator = metrics[0]["model_flops"] / 1e12
    assert sorted(loss) == steps, root
    assert 1 <= first <= last <= steps[-1], (first, last, steps)
    ranks = {int(path.stem.removeprefix("metrics_rank")): json.loads(path.read_text())
             for path in root.rglob("metrics_rank*.json")}
    assert not ranks or set(ranks) == set(range(8)), root
    assert all([m["step"] for m in rows] == steps for rows in ranks.values()), root
    selected = metrics[first - 1:last]
    all_ranks = bool(ranks) and not force_rank0
    times = [max(rows[i]["step_time_s"] for rows in ranks.values()) for i in range(len(steps))] if all_ranks else [
        row["step_time_s"] for row in metrics
    ]
    window = times[first - 1:last]
    batch = metrics[0]["batch"] * metrics[0].get("grad_accum", 1)
    tokens = 8 * metrics[0]["seq_len"] * batch
    rank_peaks = {
        rank: {name: max(m[name] for m in rows) for name in ("peak_alloc_gib", "peak_reserved_gib")}
        for rank, rows in (ranks or {0: metrics}).items()
    }
    return dict(
        run=root.name, config=config, seq_len=metrics[0]["seq_len"], tokens_per_step=tokens,
        timing_scope="slowest_rank" if all_ranks else "rank0", window=[first, last],
        step_times=times, all_step_mean_s=mean(times), steady_step_mean_s=mean(window),
        steady_median_s=median(window), steady_min_s=min(window), steady_max_s=max(window),
        tokens_per_s=tokens / mean(window), effective_mfu=100 * numerator * batch / (460 * mean(window)),
        gpu_overall_pct=mean(m["sm_active_pct"] for m in selected),
        dram_active_pct=mean(m["dram_active_pct"] for m in selected),
        mbu_pct=mean(m["mbu_pct"] for m in selected),
        device_peak_mib=max(m["gmi_used_mib_max"] or 0 for m in metrics),
        rank_peaks=rank_peaks, loss_and_grad_norm=loss,
    )


def compare(reference, candidate, gate):
    for key in ("model", "host", "image", "steps", "profile"):
        assert reference["config"][key] == candidate["config"][key], key
    for key in ("seq_len", "tokens_per_step", "timing_scope", "window"):
        assert reference[key] == candidate[key], key
    metrics = {
        "loss": (0, gate["loss_atol"], gate["loss_rtol"]),
        "grad_norm": (1, gate["grad_norm_atol"], gate["grad_norm_rtol"]),
    }
    result = {}
    for name, (idx, atol, rtol) in metrics.items():
        rows = []
        failed = []
        for step, row in reference["loss_and_grad_norm"].items():
            baseline = row[idx]
            actual = candidate["loss_and_grad_norm"][step][idx]
            difference = abs(baseline - actual)
            limit = max(atol, rtol * abs(baseline))
            rows.append({"step": step, "reference": baseline, "actual": actual,
                         "difference": difference, "limit": limit})
            if not (math.isfinite(baseline) and math.isfinite(actual) and difference <= limit):
                failed.append(step)
        result[name] = {"passed": not failed, "first_failed_step": failed[0] if failed else None,
                        "failed_steps": failed, "max_abs_difference": max(x["difference"] for x in rows),
                        "rows": rows}
    result["throughput_gain_pct"] = 100 * (candidate["tokens_per_s"] / reference["tokens_per_s"] - 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--window", type=int, nargs=2, default=[6, 10])
    parser.add_argument("--rank0", action="store_true", help="Use rank 0 for matching a run that only saved rank 0 times.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reference = collect(args.reference, *args.window, args.rank0)
    if args.candidate:
        candidate = collect(args.candidate, *args.window, args.rank0)
        gate = json.loads(Path(__file__).with_name("numerical_gate.json").read_text())
        result = {"reference": reference, "candidate": candidate, "gate": compare(reference, candidate, gate)}
    else:
        result = reference
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
