"""Run the Triton backward on CPU with TRITON_INTERPRET=1."""
import os
import sys
import torch
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_flat_qk import FlatQKNorm, _supported_norm  # noqa: E402


def normalize(x, weight, eps):
    inv = torch.rsqrt(x.float().square().mean(-1) + eps)
    return (x.float() * inv.unsqueeze(-1) * weight.float()).to(x.dtype), inv


class FlatQKTest(unittest.TestCase):

    def test_norm_guard(self):
        norm = torch.nn.RMSNorm(128, eps=1e-6, dtype=torch.bfloat16)
        norm.zero_centered_gamma = False
        self.assertTrue(_supported_norm(norm, type(norm)))
        self.assertFalse(_supported_norm(None, type(norm)))
        handle = norm.register_forward_hook(lambda *args: None)
        self.assertFalse(_supported_norm(norm, type(norm)))
        handle.remove()
        norm.zero_centered_gamma = True
        self.assertFalse(_supported_norm(norm, type(norm)))
        norm.zero_centered_gamma = False
        norm.float()
        self.assertFalse(_supported_norm(norm, type(norm)))

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_packed_gradients_and_storage(self):
        generator = torch.Generator().manual_seed(5248)
        for seq, batch in ((1, 1), (5, 2), (8, 2)):

            def sample(*shape):
                return torch.randn(*shape, dtype=torch.bfloat16, generator=generator)

            packed = sample(seq, batch, 5120)
            packed[0, 0, :128] = 0
            inputs = [x.requires_grad_() for x in (packed, sample(128), sample(128))]
            x, wq, wk = inputs
            q, k, v = x.view(seq, batch, 4, 1280).split((1024, 128, 128), dim=-1)
            expected = (normalize(q.reshape(seq, batch, 32, 128), wq, 1e-6)[0], normalize(k, wk, 1e-6)[0], v)
            gradients = [sample(h, seq, batch, 256).permute(1, 2, 0, 3)[..., ::2] for h in (32, 4, 4)]
            reference = torch.autograd.grad(expected, inputs, gradients)
            with patch('qwen_flat_qk._normalize', normalize):
                result = FlatQKNorm.apply(*inputs, 1e-6)
            for actual, target in zip(result, expected, strict=True):
                self.assertTrue(torch.equal(actual, target))
                self.assertTrue(actual.is_contiguous())
            for t in (*result[0].grad_fn.saved_tensors, *result):
                self.assertNotEqual(t.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())
            observed = torch.autograd.grad(result, inputs, gradients)
            dv = observed[0].view(seq, batch, 4, 1280)[..., 1152:]
            self.assertTrue(torch.equal(dv, gradients[2]))
            for actual, target in zip(observed, reference, strict=True):
                self.assertTrue(torch.isfinite(actual).all())
                # The CPU interpreter can truncate when converting FP32 to BF16.
                delta = torch.linalg.vector_norm(actual.float() - target.float())
                self.assertLess(float(delta / torch.linalg.vector_norm(target.float())), 0.007)


if __name__ == '__main__':
    unittest.main()
