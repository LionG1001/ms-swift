import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    @patch('qwen_staged_return.VERIFY_WARMUP', True)
    def test_roundtrip_and_failures(self):
        import contextlib
        import sys
        import torch
        from qwen_staged_return import install
        from types import SimpleNamespace as NS

        class Event:

            def query(self):
                return True

            def record(self):
                pass

        s = NS(wait_stream=lambda _: None, wait_event=lambda e: None, synchronize=lambda: None)
        fake = NS(
            stream=lambda stream: contextlib.nullcontext(),
            current_stream=lambda: s,
            Event=Event,
            memory_allocated=lambda: 1 << 35,
        )

        class A:

            @staticmethod
            def backward(ctx, dy):
                return dy

        def bwd():
            for i in range(17):
                assert A.backward(None, i) == i

        schedule = NS(backward_step=bwd)
        pager = NS(stream=s, paged=[])

        def populate():
            for i in range(200):
                v = torch.randint(-32768, 32767, (i + 3, 7), dtype=torch.int16)
                if i % 3:
                    v = v.view(torch.bfloat16)
                pager.paged.append(({'x': v}, 'x', v.device, v))

        with (
                patch.object(torch, 'musa', fake, create=True),
                patch.dict(sys.modules, {'qwen_joint_fa': NS(PackedAttention=A)}),
                patch.object(torch.Tensor, 'record_stream', lambda x, s: None),
        ):
            job = install(pager, schedule)
            for i in range(19):
                populate()
                refs = [(x, t.view(torch.int16).clone()) for x, _, _, t in pager.paged]
                job.remaining = 32
                for _ in range(31):
                    schedule.backward_step()
                assert not job.active and not job.copies
                schedule.backward_step()
                assert job.done and len(job.copies) == 200
                job.consume()
                assert job.joined == i + 1 and not pager.paged
                assert all(torch.equal(x['x'].view(torch.int16), t) for x, t in refs)
            assert job.slices == 12 * 19
            job.report(0)
            populate()
            job.arm()
            job.tick()
            job.consume()
            assert job.skips == 1 and len(pager.paged) == 200
            fake.memory_allocated = lambda: 61 << 30
            job.arm()
            assert job.skips == 2 and not job.active
            fake.memory_allocated = lambda: 0
            job.joined = 0
            job.arm()
            for _ in range(12):
                job.tick()
            job.copies[0][2].view(torch.int16)[0, 0].bitwise_xor_(1)
            try:
                job.consume()
            except RuntimeError as e:
                assert 'payload mismatch' in str(e)
            else:
                raise AssertionError
            print('PASS 19 x 32, partial, shortage, bit flip')
