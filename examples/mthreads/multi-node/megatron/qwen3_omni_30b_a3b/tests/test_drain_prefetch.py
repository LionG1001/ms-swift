"""CPU tests on the exact training package. Simulate stream ordering and 16-bit payloads."""
import contextlib
import os
import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import qwen_optimizer_state_paging as mod  # noqa: E402


class MockGPU:

    def __init__(self, x):
        self.x = x
        self.device = Obj(type='musa')
        self.dtype = x.dtype
        self.shape = x.shape

    def record_stream(self, s):
        self.dest = s

    def copy_(self, host, non_blocking):
        assert non_blocking and self.dest
        self.x.copy_(host.x)

    def view(self, dtype):
        return self.x.view(dtype)


class Host:

    def __init__(self, x):
        self.x = torch.empty(x.x.shape, dtype=x.x.dtype)
        self.shape = x.shape

    def numel(self):
        return self.x.numel()

    def element_size(self):
        return self.x.element_size()

    def copy_(self, v, non_blocking):
        assert non_blocking
        self.x.copy_(v.x)

    def view(self, t):
        return self.x.view(t)

    def to(self, device, non_blocking):
        return MockGPU(self.x.clone())


class FakeAdam:

    def __init__(self):
        self.capturable = False
        self.state = {
            12: {
                k: MockGPU(torch.arange(-6, 8, dtype=torch.int16).view(v))
                for k, v in mod._STATE_DTYPES.items()
            }
        }


class Tests(unittest.TestCase):

    def setUp(self):
        self.log = []
        self.used = 24 * 1024**3
        self.main = Obj(synchronize=lambda: self.log.append('sync'), wait_event=lambda _: self.log.append('wait'))
        self.side = Obj(wait_stream=lambda _: self.log.append('fork'))
        self.ev = Obj(query=lambda: True, record=lambda: self.log.append('record'))
        self.gpu = Obj(
            memory_allocated=lambda: self.used,
            current_stream=lambda: self.main,
            stream=lambda _: contextlib.nullcontext(),
            Stream=lambda: self.side,
            Event=lambda: self.ev)
        self.enterContext(patch.object(torch, 'musa', self.gpu, create=True))
        self.enterContext(
            patch.object(
                torch,
                'empty_like',
                side_effect=lambda t, device, **kw: Host(t)
                if device == 'cpu' else MockGPU(torch.empty(t.shape, dtype=t.x.dtype))))
        self.adam = FakeAdam()
        self.state = self.adam.state[12]
        self.p = mod.OptimizerStatePager([self.adam])
        self.p.stream = self.side

    def check(self):
        for v in self.state.values():
            self.assertIsInstance(v, MockGPU)
            self.assertTrue(torch.equal(v.x.view(torch.int16), torch.arange(-6, 8, dtype=torch.int16)))

    def test_roundtrip(self):
        for i in (1, 2):
            self.assertEqual(self.p.evict(), 84)
            self.p.prefetch()
            self.p.prefetch()
            self.assertIsInstance(self.state['exp_avg'], Host)
            self.p.restore()
            self.p.restore()
            self.assertEqual((self.p.launched, self.p.joined, self.p.ready, self.p.verified_bytes), (i, i, i, 84))
            self.check()
        self.assertEqual(self.log, ['sync', 'fork', 'record', 'wait'] * 2)

    def test_capacity(self):
        self.used = 60 * 1024**3
        self.p.evict()
        self.p.prefetch()
        self.p.restore()
        self.assertEqual((self.p.launched, self.p.shortage), (0, 1))
        self.check()

    def test_fail_before_publish(self):
        self.p.evict()
        self.p.prefetch()
        self.p.pending[1][-1][2].x[0] = 37
        with self.assertRaises(RuntimeError):
            self.p.restore()
        self.assertTrue(all(isinstance(t, Host) for t in self.state.values()))

    def test_schedule(self):
        for stage, count in ((0, 32), (0, 3), (1, 32)):
            self.log.clear()
            fake = Obj(backward_step=lambda: self.log.append('b'))
            ps = Obj(
                get_pipeline_model_parallel_world_size=lambda: 2,
                get_virtual_pipeline_model_parallel_world_size=lambda: None,
                get_pipeline_model_parallel_rank=lambda: stage)
            mods = {
                'transformer_engine.pytorch.optimizers': Obj(FusedAdam=FakeAdam),
                'megatron.core': Obj(parallel_state=ps),
                'megatron.core.num_microbatches_calculator': Obj(get_num_microbatches=lambda: None),
                'megatron.core.pipeline_parallel': Obj(schedules=fake)
            }

            def train():
                for _ in range(count):
                    fake.backward_step()
                trainer.optimizer.step()
                return 123

            trainer = Obj(
                args=Obj(num_microbatches=count), train_step=train, optimizer=Obj(optimizer=self.adam, step=self.check))
            with patch.dict(sys.modules, mods), patch.dict(
                    os.environ, QWEN_DRAIN_PREFETCH='1', QWEN_ONE_GATHER='0'), patch('atexit.register'):
                mod.install(trainer, 8 * stage)
                self.assertEqual(trainer.train_step(), 123)
                self.assertEqual(self.log, ['sync'] + ['b'] * (count - 1) +
                                 (['fork', 'record', 'b', 'wait'] if stage == 0 else ['b']))


if __name__ == '__main__':
    unittest.main()
