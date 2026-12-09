"""Capture one steady Megatron step with torch.profiler (CPU + MUSA).

S5000_PROFILE=1 wraps train_step on the ranks in S5000_PROFILE_RANKS.
The defaults capture step 4 on local rank 0 of each node. The Chrome trace
is written before train_step returns, then the profiler object is dropped.
Use a separate run with profiling disabled for throughput and MFU.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Set

import torch
from torch.profiler import ProfilerActivity, profile

from swift.megatron.callbacks.base import MegatronCallback
from swift.megatron.callbacks.mapping import megatron_callbacks_map
from swift.utils import get_logger

logger = get_logger()


def _profile_ranks() -> Set[int]:
    raw = os.environ.get("S5000_PROFILE_RANKS", "").strip()
    if raw:
        return {int(part) for part in raw.split(",") if part.strip()}
    nproc = int(
        os.environ.get("LOCAL_WORLD_SIZE")
        or os.environ.get("NPROC_PER_NODE")
        or os.environ.get("S5000_N_GPU")
        or "8"
    )
    nnodes = int(os.environ.get("NNODES") or os.environ.get("S5000_NNODES") or "1")
    return {node * nproc for node in range(nnodes)}


class S5000ProfilerCallback(MegatronCallback):
    def __init__(self, trainer):
        super().__init__(trainer)
        self.enabled = os.environ.get("S5000_PROFILE", "0") == "1"
        self.rank = int(os.environ.get("RANK", "0"))
        self.ranks = _profile_ranks()
        self.active = self.enabled and self.rank in self.ranks
        self.record_step = int(os.environ.get("S5000_PROFILE_STEP", "4"))
        self.out_dir = Path(os.environ.get("S5000_METRICS_DIR", self.args.output_dir)) / "profiler"
        self.prof = None
        self._seen = 0
        self._orig = None

    def on_train_begin(self):
        if not self.active:
            if self.enabled and self.rank == 0:
                logger.info("[s5000_profiler] enabled, ranks=%s", sorted(self.ranks))
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        trainer = self.trainer
        self._orig = trainer.train_step
        record_step = self.record_step

        def _train_step(*args, **kwargs):
            self._seen += 1
            if self._seen != record_step:
                return self._orig(*args, **kwargs)
            activities = [ProfilerActivity.CPU, ProfilerActivity.MUSA]
            self.prof = profile(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_modules=False,
            )
            logger.info("[s5000_profiler] rank %s recording train step %s", self.rank, record_step)
            self.prof.__enter__()
            try:
                return self._orig(*args, **kwargs)
            finally:
                prof = self.prof
                self.prof = None
                prof.__exit__(None, None, None)
                try:
                    self._export(prof)
                except Exception as exc:
                    logger.info("[s5000_profiler] rank %s export failed: %s", self.rank, exc)
                del prof

        trainer.train_step = _train_step
        logger.info(
            "[s5000_profiler] rank %s will record step %s into %s",
            self.rank,
            self.record_step,
            self.out_dir,
        )

    def _export(self, prof) -> None:
        trace_path = self.out_dir / f"trace_rank{self.rank}.json"
        summary_path = self.out_dir / f"summary_rank{self.rank}.json"
        temporary_trace = trace_path.with_suffix(".tmp.json")
        try:
            prof.export_chrome_trace(str(temporary_trace))
            temporary_trace.replace(trace_path)
        except Exception as exc:
            logger.info("[s5000_profiler] rank %s chrome export failed: %s", self.rank, exc)
            return
        logger.info("[s5000_profiler] rank %s wrote Chrome trace to %s", self.rank, trace_path)
        if os.environ.get("S5000_PROFILE_TABLE", "1") == "1":
            try:
                table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=40)
                (self.out_dir / f"table_rank{self.rank}.txt").write_text(table, encoding="utf-8")
            except Exception as exc:
                logger.info("[s5000_profiler] rank %s table export failed: %s", self.rank, exc)
        try:
            from analyze_trace import analyze
        except ModuleNotFoundError as exc:
            if exc.name != "analyze_trace":
                raise
            return

        report = analyze(trace_path)
        report["record_step"] = self.record_step
        report["rank"] = self.rank
        summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "[s5000_profiler] rank %s kernel_self=%.3fs gpu_active=%.3fs idle=%.3fs comm_exposed=%.3fs gaps=%s trace=%s",
            self.rank,
            report["kernel_self_s"],
            report["gpu_active_union_s"],
            report["gpu_idle_in_span_s"],
            report["communication_exposed_s"],
            report["main_stream_gaps_over_50us"],
            trace_path,
        )

    def on_train_end(self):
        if self._orig is not None:
            self.trainer.train_step = self._orig
            self._orig = None
        if self.active and self._seen < self.record_step:
            logger.info(
                "[s5000_profiler] rank %s saw %s steps, did not reach step %s",
                self.rank,
                self._seen,
                self.record_step,
            )


megatron_callbacks_map["s5000_profiler"] = S5000ProfilerCallback
