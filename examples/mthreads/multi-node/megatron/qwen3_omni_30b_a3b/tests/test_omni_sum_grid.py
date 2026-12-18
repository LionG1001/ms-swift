import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_peer_order(self):
        from itertools import permutations
        for order in permutations(range(4)):
            mask = sum(peer << (2 * k) for k, peer in enumerate(order))
            for valid in range(16):
                before = [bool(valid & (1 << p)) for p in order]
                after = [bool(valid & (1 << ((mask >> (2 * k)) & 3))) for k in range(4)]
                self.assertEqual(before, after)
