import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    @patch('qwen_promote.VERIFY_WARMUP', True)
    def test_post_vote(self):
        from collections import Counter
        from qwen_promote import make_promotion
        from types import SimpleNamespace as NS
        checks, counts = {}, Counter()
        fn = make_promotion(True, object(), True, lambda layer: True, checks, lambda w: [NS(data_ptr=lambda: w)],
                            counts)
        layer = NS(token_dispatcher=NS(_qwen_physical=False), experts=NS(linear_fc1=1, linear_fc2=2))
        self.assertTrue(fn(layer))
        self.assertFalse(fn(layer))
        self.assertEqual(checks, {1: 4, 2: 4})
        self.assertEqual(counts['promoted'], 1)

    @patch('qwen_promote.VERIFY_WARMUP', False)
    def test_promotion_without_reference_allocations(self):
        from collections import Counter
        from qwen_promote import make_promotion
        from types import SimpleNamespace as NS
        checks = {}
        promote = make_promotion(True, object(), True, lambda layer: True, checks, lambda w: [NS(data_ptr=lambda: w)],
                                 Counter())
        layer = NS(token_dispatcher=NS(_qwen_physical=False), experts=NS(linear_fc1=1, linear_fc2=2))
        self.assertTrue(promote(layer))
        self.assertTrue(layer.token_dispatcher._qwen_physical)
        self.assertEqual(checks, {})
        bad = NS(token_dispatcher=NS(_qwen_physical=False), experts=NS(linear_fc1=3, linear_fc2=3))
        with self.assertRaisesRegex(RuntimeError, 'alias'):
            promote(bad)
