import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_post_vote(self):
        from types import SimpleNamespace as NS
        from collections import Counter
        from qwen_promote import make_promotion
        checks, counts = {}, Counter()
        fn = make_promotion(True, object(), True, lambda layer: True, checks, lambda w: [NS(data_ptr=lambda: w)],
                            counts)
        layer = NS(token_dispatcher=NS(_qwen_physical=False), experts=NS(linear_fc1=1, linear_fc2=2))
        self.assertTrue(fn(layer))
        self.assertFalse(fn(layer))
        self.assertEqual(checks, {1: 4, 2: 4})
        self.assertEqual(counts["promoted"], 1)
