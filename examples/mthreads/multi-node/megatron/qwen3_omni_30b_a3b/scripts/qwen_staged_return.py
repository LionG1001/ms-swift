"""Return small Adam state batches during only the final PP0 backward."""

import time
import torch
from functools import wraps
from qwen_runtime import VERIFY_WARMUP


class StagedReturn:

    def __init__(self, pager):
        self.pager = pager
        self.slices = self.launched = self.joined = self.hot = self.verified = self.skips = 0
        self.elapsed = 0.0
        self.remaining = 0
        self.active = False
        self.copies = []
        self.done = None
        self.batches = 12

    def arm(self):
        if self.done is not None or self.copies or self.active or not self.pager.paged:
            raise RuntimeError('Invalid state before staged return')
        self.size = sum(x.numel() * x.element_size() for _, _, _, x in self.pager.paged)
        self.moved = self.part = 0
        if torch.musa.memory_allocated() + self.size > 60 * 1024**3:
            self.skips += 1
            return
        self.active = True
        self.launched += 1

    def tick(self):
        if not self.active:
            return
        start = time.perf_counter()
        p = self.pager
        j = len(self.copies)
        self.part += 1
        stream = torch.musa.current_stream()
        while self.moved * self.batches < self.size * self.part:
            state, key, device, host = p.paged[len(self.copies)]
            target = torch.empty_like(host, device=device)
            self.copies.append((state, key, target, host))
            self.moved += target.numel() * target.element_size()
        p.stream.wait_stream(stream)
        try:
            with torch.musa.stream(p.stream):
                for _, _, v, h in self.copies[j:]:
                    v.record_stream(p.stream)
                    v.copy_(h, non_blocking=True)
                if self.moved == self.size:
                    self.done = torch.musa.Event()
                    self.done.record()
                    self.active = False
        except BaseException:
            p.stream.synchronize()
            raise
        self.slices += 1
        self.elapsed += time.perf_counter() - start

    def consume(self):
        self.remaining = 0
        if self.active:
            # Abnormal return or fewer attention backwards. Host state is authoritative.
            self.pager.stream.synchronize()
            self.active = False
            self.copies = []
            self.skips += 1
        if self.done is None:
            return
        self.hot += int(self.done.query())
        torch.musa.current_stream().wait_event(self.done)
        if len(self.copies) != len(self.pager.paged):
            raise RuntimeError('Incomplete staged return')
        for (state, name, x, h), (target, key, dev, host) in zip(self.copies, self.pager.paged, strict=True):
            if state is not target or name != key or host is not h or state[name] is not h or x.device != dev:
                raise RuntimeError('Paged Adam state changed during staged return')
        if VERIFY_WARMUP and not self.joined:
            for _, _, x, h in self.copies:
                expected = h.to(x.device, non_blocking=True)
                if not torch.equal(expected.view(torch.int16), x.view(torch.int16)):
                    raise RuntimeError('Staged return payload mismatch')
                del expected
            self.verified = self.size
        for state, name, x, _ in self.copies:
            state[name] = x
        self.pager.paged.clear()
        self.copies = []
        self.done = None
        self.joined += 1

    def report(self, rank):
        print(
            f'STAGED_RETURN rank={rank} sent={self.launched} joined={self.joined} '
            f'slices={self.slices} ready={self.hot} verified={self.verified} '
            f'skipped={self.skips} pending={int(self.done is not None or self.active)} '
            f'host_s={self.elapsed:.6f}',
            flush=True,
        )


def install(pager, schedules):
    from qwen_joint_fa import PackedAttention

    job = StagedReturn(pager)
    orig = schedules.backward_step
    attn = PackedAttention.backward

    @wraps(orig)
    def backward_step(*args, **kwargs):
        if job.remaining:
            job.remaining -= 1
            if not job.remaining:
                job.arm()
        return orig(*args, **kwargs)

    @wraps(attn)
    def backward(ctx, dy):
        result = attn(ctx, dy)
        if job.active:
            job.tick()
        return result

    schedules.backward_step = backward_step
    PackedAttention.backward = staticmethod(backward)
    return job
