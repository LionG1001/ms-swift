"""Measure Python collections and slow TE forward calls within each training step."""

import gc
from functools import wraps
from threading import get_native_id
from time import perf_counter_ns, thread_time_ns


class GcTiming:
    def __init__(self, grouped_linear, *, freeze_heap=False):
        self.grouped_linear = grouped_linear
        self.original_forward = vars(grouped_linear)['forward']
        self.started = None
        self.active_collection = None

        forward = self.original_forward.__func__

        @wraps(forward)
        def timed_forward(*args, **kwargs):
            step_start = self.started
            if step_start is None:
                return forward(*args, **kwargs)
            start = perf_counter_ns()
            cpu_start = thread_time_ns()
            output = forward(*args, **kwargs)
            elapsed = perf_counter_ns() - start
            if elapsed >= 20_000_000 and self.started == step_start:
                self.slow_forwards.append(
                    (
                        get_native_id(),
                        start - step_start,
                        elapsed,
                        thread_time_ns() - cpu_start,
                    )
                )
            return output

        self.unfreeze_on_close = False
        self.frozen_objects = 0
        if freeze_heap and gc.isenabled():
            # Keep existing permanent objects frozen. The training process exits after this run.
            self.unfreeze_on_close = gc.get_freeze_count() == 0
            gc.collect()
            gc.freeze()
            self.frozen_objects = gc.get_freeze_count()
        grouped_linear.forward = staticmethod(timed_forward)
        gc.callbacks.append(self.record_collection)

    def begin_step(self):
        self.collections = []
        self.slow_forwards = []
        self.totals = [[0, 0] for _ in range(3)]
        self.started = perf_counter_ns()

    def end_step(self):
        self.started = None
        return {
            'frozen_objects': self.frozen_objects,
            'count_and_total_ns_by_generation': self.totals,
            'slow_collections_ns': self.collections,
            'slow_te_forwards_ns': self.slow_forwards,
        }

    def record_collection(self, phase, info):
        if phase == 'start':
            if self.started is not None:
                self.active_collection = (perf_counter_ns(), thread_time_ns())
            return
        active, self.active_collection = self.active_collection, None
        if active is None or self.started is None:
            return
        start, cpu_start = active
        elapsed = perf_counter_ns() - start
        generation = info['generation']
        totals = self.totals[generation]
        totals[0] += 1
        totals[1] += elapsed
        if elapsed >= 2_000_000:
            self.collections.append(
                (
                    get_native_id(),
                    generation,
                    start - self.started,
                    elapsed,
                    thread_time_ns() - cpu_start,
                    info['collected'],
                    info['uncollectable'],
                )
            )

    def close(self):
        gc.callbacks.remove(self.record_collection)
        self.grouped_linear.forward = self.original_forward
        if self.unfreeze_on_close:
            gc.unfreeze()
