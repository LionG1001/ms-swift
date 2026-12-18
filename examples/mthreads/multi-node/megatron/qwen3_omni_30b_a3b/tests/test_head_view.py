import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_flash_direct_bwd import _backward  # noqa: E402
from qwen_flash_direct_output import _validate_layout  # noqa: E402


class HeadViewTest(unittest.TestCase):

    def test_require_both_adapters_and_paired_rotary(self):
        options = dict(
            QWEN_FLASH_DIRECT_BWD='1',
            QWEN_FLASH_DIRECT_OUTPUT='1',
            QWEN_MROPE='1',
            QWEN_MROPE_BATCH_FIRST='1',
            QWEN_MROPE_PAIRED='1',
            QWEN_MROPE_PAIRED_BLOCK='2048')
        _validate_layout(options)
        for key in options:
            with self.subTest(key=key), self.assertRaises(ValueError):
                _validate_layout(dict(options, **{key: '0'}))

    def test_dense_backward_strides(self):

        def heads(n):
            return torch.randn(2, n, 9, 128).transpose(1, 2)

        q, k, v = heads(32), heads(4), heads(4)
        out = torch.randn(9, 2, 32, 128).transpose(0, 1)
        dy = torch.randn_like(out)
        ctx = SimpleNamespace(
            saved_tensors=(q, k, v, out, torch.ones(2, 32, 9), None),
            dropout_p=0.,
            softmax_scale=128**-0.5,
            alibi_slopes=None,
            causal=True,
            window_size=(-1, 0),
            softcap=0.,
            deterministic=False)

        def operation(upstream, query, key, value, output, lse, dq, dk, dv, *args):
            self.assertEqual(upstream.data_ptr() == dy.data_ptr(), enabled)
            self.assertEqual(output.data_ptr() == out.data_ptr(), enabled)
            self.assertTrue(torch.equal(upstream.transpose(1, 2), dy))
            self.assertTrue(torch.equal(output.transpose(1, 2), out))
            for src, dst in zip((query, key, value), (dq, dk, dv)):
                self.assertTrue(src.is_contiguous() and dst.is_contiguous())
                dst.copy_(src)
            return dq, dk, dv

        for enabled in (False, True):
            with patch.dict('os.environ', QWEN_ATTENTION_BHSD=str(int(enabled))):
                grads = _backward(operation, ctx, dy)
                for actual, expected in zip(grads[:3], (q, k, v)):
                    self.assertTrue(torch.equal(actual, expected))
        with patch.dict('os.environ', QWEN_ATTENTION_BHSD='1'):
            with self.assertRaisesRegex(RuntimeError, 'output layout'):
                _backward(operation, ctx, dy.contiguous())
            ctx.saved_tensors = (q.contiguous(), *ctx.saved_tensors[1:])
            with self.assertRaisesRegex(RuntimeError, 'head-major'):
                _backward(operation, ctx, dy)
