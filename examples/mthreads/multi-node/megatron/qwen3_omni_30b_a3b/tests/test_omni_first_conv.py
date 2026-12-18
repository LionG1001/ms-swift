import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_single_channel_stride(self):
        import torch
        x = torch.randn(3, 1, 100, 128, dtype=torch.bfloat16).transpose(2, 3)
        packed = x[:, 0].contiguous().as_strided(x.shape, (12800, 1, 100, 1))
        self.assertTrue(packed.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(torch.equal(x.view(torch.int16), packed.view(torch.int16)))
