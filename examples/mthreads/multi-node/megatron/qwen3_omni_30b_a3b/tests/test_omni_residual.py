import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_one_consumer(self):
        import torch
        import qwen_residual as res
        x = torch.ones(4, dtype=torch.bfloat16)
        ticket = [1]
        res.pending[res.key(x, 'basic')] = (ticket, x)
        self.assertIs(res.consume(x, 'basic'), x)
        self.assertIsNone(res.consume(x, 'basic'))
        self.assertEqual(ticket, [2])
