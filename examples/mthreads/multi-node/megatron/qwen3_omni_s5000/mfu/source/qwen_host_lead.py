"""Is the GPU busy while the host blocks in counts.cpu()? (baseline, non-invasive)

Per layer around the stock dispatch_postprocess, which blocks on counts.cpu():
  ev0.record() ; t0 = perf_counter() ; call (blocks) ; ev1.record() ; t1 = perf_counter()
  host_wall = t1 - t0
  gpu_busy  = ev0.elapsed_time(ev1)  = GPU time between the two stream markers
If gpu_busy ~= host_wall the GPU was busy the whole time the host waited (the CPU is ahead and the
wait costs nothing). If gpu_busy ~= 0 the GPU had drained and sat idle (real loss).
ev0 completes before the host blocks (the sync waits for it), so reading ev0.elapsed_time(ev1)
later is safe. Probes are polled on subsequent calls; nothing synchronises the pipeline.
"""
import os
import time

import torch

_pending = []
_done = []
_installed = False
_reported = [False]


def install():
    global _installed
    if _installed or os.environ.get("QWEN_HOST_LEAD", "0") != "1":
        return
    from megatron.core.transformer.moe import token_dispatcher

    original = token_dispatcher.MoEAllGatherTokenDispatcher.dispatch_postprocess

    def dispatch_postprocess(self, hidden_states, probs):
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        ev0.record()
        t0 = time.perf_counter()
        out = original(self, hidden_states, probs)
        ev1.record()
        t1 = time.perf_counter()
        _pending.append((ev0, ev1, (t1 - t0) * 1e3))

        still = []
        for item in _pending:
            ev1_ = item[1]
            if ev1_.query():
                _done.append(item)
            else:
                still.append(item)
        _pending[:] = still

        if len(_done) >= 512:
            host = sorted(d[2] for d in _done)
            gpu = sorted(d[0].elapsed_time(d[1]) for d in _done)
            n = len(host)
            h50, g50 = host[n // 2], gpu[n // 2]
            busy = sum(1 for d in _done if d[0].elapsed_time(d[1]) >= 0.8 * d[2])
            print(
                f"QWEN_HOST_LEAD rank={os.environ.get('RANK', '?')} n={n} "
                f"host_wait p50={h50:.2f}ms p90={host[9 * n // 10]:.2f}ms | "
                f"gpu_busy p50={g50:.2f}ms p90={gpu[9 * n // 10]:.2f}ms | "
                f"GPU busy>=80% of the wait in {100 * busy // n}% of layers",
                flush=True,
            )
            _done.clear()
        return out

    token_dispatcher.MoEAllGatherTokenDispatcher.dispatch_postprocess = dispatch_postprocess
    _installed = True
