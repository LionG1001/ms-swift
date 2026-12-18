import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_packing_order(self):
        import torch
        index = torch.arange(2 * 32 * 8192)
        logical = ((index // 8) % 8192) * 64 + index % 8 + (index // 65536) * 8
        dest = (logical % 64) * 8192 + logical // 64
        reference = index.view(8192, 2, 32).permute(1, 2, 0).reshape(-1)
        self.assertTrue(torch.equal(reference[dest], logical))
        self.assertEqual(dest.unique().numel(), len(index))
