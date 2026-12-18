import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_delta_order(self):
        import torch
        dy = torch.randn(7, 128, dtype=torch.bfloat16)
        y = torch.randn_like(dy)
        ref = (y.float() * dy.float()).sum(-1)
        tile = (y.float() * dy.float()).view(-1, 16, 8).sum(-1)
        torch.testing.assert_close(tile.sum(-1), ref, rtol=1e-5, atol=1e-5)
