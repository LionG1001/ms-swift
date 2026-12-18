import os
import sys
import torch
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_mrope import _rotate_grouped_heads, rotate_pairs  # noqa: E402


class LayoutTest(unittest.TestCase):

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_layout_and_strided_gradients(self):
        gen = torch.Generator().manual_seed(252)

        def data(heads):
            return torch.randn((9, 2, heads, 128), dtype=torch.bfloat16, generator=gen)

        c, s = data(1), data(1)
        for h in (4, 32):
            q = data(h)
            grad = data(h).transpose(0, 1).contiguous().transpose(0, 1)
            out = torch.empty_like(q.transpose(0, 1).contiguous()).transpose(0, 1)
            packed = torch.empty((2, h, 9, 128), dtype=q.dtype).permute(2, 0, 1, 3)
            packed_grad = grad.permute(1, 2, 0, 3).contiguous().permute(2, 0, 1, 3)
            for back, value, bhsd in [(False, q, False), (True, grad, False), (False, q, True),
                                      (True, packed_grad, False)]:
                target = torch.empty(q.shape, dtype=q.dtype) if back else (packed if bhsd else out)
                tile, heads = (4, 8) if h == 32 else (8, 4)
                _rotate_grouped_heads[((18 + tile - 1) // tile, h // heads)](
                    value,
                    c,
                    s,
                    target,
                    18,
                    2,
                    h,
                    64,
                    *value.stride(),
                    tile,
                    heads,
                    back,
                    True,
                    not back,
                    bhsd,
                    num_warps=8,
                    enable_fp_fusion=False)
                ref = rotate_pairs(value, c, s, 2048, backward=back)
                self.assertTrue(torch.equal(target, ref))
