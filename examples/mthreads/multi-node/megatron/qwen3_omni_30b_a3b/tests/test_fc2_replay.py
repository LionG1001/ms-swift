import os
import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_fc2_replay import Replay  # noqa: E402
from qwen_weighted_swiglu import _backward, _forward  # noqa: E402


class ReplayTest(unittest.TestCase):

    @unittest.skipUnless(os.getenv('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_values_and_derivatives(self):
        g = torch.Generator().manual_seed(131)
        for n in (1, 7, 23):
            # The host interpreter represents values in FP32. Device checks cover BF16.
            source = torch.randn(n, 1536, generator=g, requires_grad=True)
            prob = torch.randn(n, 1, generator=g, requires_grad=True)
            dy = torch.randn(n, 768, generator=g)
            y = torch.empty_like(dy)
            dx = torch.empty_like(source)
            dw = torch.empty_like(prob)
            _forward[(n, )](source.detach(), prob.detach(), y, 768, 1024, num_warps=4)
            _backward[(n, )](source.detach(), prob.detach(), dy, dx, dw, 768, 1024, num_warps=4)
            out = Replay.apply(source, prob, dy)
            out.backward(dy)
            for expected, actual in [(y, out), (dx, source.grad), (dw, prob.grad)]:
                self.assertTrue(torch.equal(expected, actual))

    def test_reject_another_gradient(self):
        dy = torch.ones(2, 768)
        ctx = SimpleNamespace(saved_tensors=(dy, None, None))
        with self.assertRaisesRegex(RuntimeError, 'gradient changed'):
            Replay.backward(ctx, dy.clone())

    def test_reject_wrong_width(self):
        with self.assertRaisesRegex(RuntimeError, 'gradient'):
            Replay.forward(None, torch.empty(1, 1536), torch.empty(1, 1), torch.empty(1, 767))
