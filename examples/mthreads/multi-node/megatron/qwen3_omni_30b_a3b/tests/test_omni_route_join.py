import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_unpack(self):
        import os
        if os.environ.get('TRITON_INTERPRET') != '1':
            self.skipTest('Triton interpreter required')
        import torch
        from qwen_route_join import _route_grad
        mask = torch.arange(8 * 32).view(8, 32) % 5 == 2
        mask[3] = False
        indices = torch.arange(64).flip([0]).view(8, 8)
        values = torch.arange(64, dtype=torch.bfloat16)
        result = torch.empty_like(mask, dtype=values.dtype)
        _route_grad[(1, )](mask, indices, values, result, 8)
        expected = torch.zeros_like(result)
        for i in range(8):
            expected[i, mask[i]] = values[indices[i, :mask[i].sum()]]
        self.assertTrue(torch.equal(result, expected))
