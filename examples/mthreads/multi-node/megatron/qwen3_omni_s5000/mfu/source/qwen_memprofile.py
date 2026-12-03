"""Memory profile of the profiler-captured step: force profile_memory=True on
torch.profiler.profile and dump torch.musa.memory_summary() when the profiler
exits, so the trace's "memory" events show which tensors are alive at the peak.
Enabled with QWEN_MEMPROFILE=1 (install() is a no-op otherwise).
"""

import os


def install():
    if os.environ.get("QWEN_MEMPROFILE", "0") != "1":
        return
    import torch
    import torch.profiler as tp

    original_init = tp.profile.__init__
    original_exit = tp.profile.__exit__

    def init(self, *args, **kwargs):
        kwargs.setdefault("profile_memory", True)
        kwargs.setdefault("record_shapes", True)
        original_init(self, *args, **kwargs)

    def exit_(self, exc_type, exc, tb):
        result = original_exit(self, exc_type, exc, tb)
        try:
            rank = os.environ.get("RANK", "0")
            trial = os.environ.get("TRIAL", "trial")
            out = f"/repro/trials/{trial}/mem_summary_rank{rank}.txt"
            with open(out, "w", encoding="utf-8") as handle:
                handle.write(torch.musa.memory_summary(verbose=True) if hasattr(torch.musa, "memory_summary") else "no memory_summary\n")
            print(f"QWEN_MEMPROFILE wrote {out}", flush=True)
        except Exception as exc2:
            print(f"QWEN_MEMPROFILE summary failed: {exc2!r}", flush=True)
        return result

    tp.profile.__init__ = init
    tp.profile.__exit__ = exit_
    if int(os.environ.get("RANK", "0")) == 0:
        print("QWEN_MEMPROFILE active: profiler records memory events + memory_summary on exit", flush=True)
