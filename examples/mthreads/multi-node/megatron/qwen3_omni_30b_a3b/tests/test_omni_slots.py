import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_permutation(self):
        from qwen_slot_plan import plan
        for rows in [[0] * 32, [10000] + [1] * 31, list(range(0, 8192, 256))]:
            order = plan(rows)
            self.assertEqual(sorted(order), list(range(32)))
            self.assertEqual(order, plan(rows))
            moved = [rows[i] for i in order]
            self.assertEqual([moved[order.index(i)] for i in range(32)], rows)
