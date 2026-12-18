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

    def test_tile_loads(self):
        from itertools import permutations
        from qwen_slot_plan import plan
        from random import Random

        rng = Random(5248)
        for mps, period in [(56, 7), (60, 5)]:
            for _ in range(4):
                rows = [rng.randrange(8192) for _ in range(32)]
                order = plan(rows, mps)
                self.assertEqual(sorted(order), list(range(32)))
                bins = [order[i::period] for i in range(period)]
                extra = 32 % period

                def worst(groups, tiles):
                    # Independent simulation of a cyclic grid, one CTA per output tile.
                    work = [0] * mps
                    for i, group in enumerate(groups):
                        load = sum((rows[j] + 127) // 128 for j in group)
                        for t in range(i * tiles, (i + 1) * tiles):
                            work[t % mps] += load
                    return max(work)

                candidates = [
                    left + right for left in permutations(bins[:extra]) for right in permutations(bins[extra:])
                ]
                for tiles in (48, 24):
                    self.assertEqual(worst(bins, tiles), min(worst(b, tiles) for b in candidates))
        with self.assertRaises(ValueError):
            plan([0] * 32, 64)
