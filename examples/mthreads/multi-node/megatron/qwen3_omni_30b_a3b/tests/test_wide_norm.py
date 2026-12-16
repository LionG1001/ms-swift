import os
import sys
import torch
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_wide_norm import wide  # noqa: E402


class NormTest(unittest.TestCase):

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_scale_and_input_derivatives(self):
        gen = torch.Generator().manual_seed(438)
        x = torch.randn((128, 2048), generator=gen).bfloat16()
        x[0] = 0
        d = torch.randn(x.shape, generator=gen).bfloat16()
        g = torch.randn(2048, generator=gen).bfloat16()
        a = x.float().requires_grad_()
        w = g.float().requires_grad_()
        inv = (a.square().mean(-1) + 1.e-6).rsqrt()
        ref = torch.autograd.grad(a * inv[:, None] * w, (a, w), d.float())
        result = wide(d, x, inv.detach(), g, 64, 1, 8)
        for actual, expected in zip(result, ref, strict=True):
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertLess(float((actual.float() - expected).norm() / expected.norm()), .007)
