import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_cache_identity_and_order(self):
        import torch
        from collections import Counter
        from unittest.mock import Mock
        from qwen_forward_splits import device_counts
        x = torch.zeros(1)
        rows = list(range(32))
        cache, counts = Mock(), Counter()
        v = torch.tensor(rows, dtype=torch.int32)
        cache.get.return_value = v
        self.assertIs(device_counts(cache, rows, x, counts), v)
        self.assertEqual(counts["split_check"], 1)
        with self.assertRaises(RuntimeError):
            device_counts(cache, rows[::-1], x, counts)
        self.assertTrue(torch.equal(device_counts(None, rows, x, counts), v))
