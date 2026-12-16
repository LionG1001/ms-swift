"""Test temporary expert ownership and communication order without hardware."""
import importlib.util
import random
import unittest
from pathlib import Path

source = Path(__file__).resolve().parents[1] / 'scripts/qwen_balance_plan.py'
spec = importlib.util.spec_from_file_location('qwen_balance_plan', source)
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class PlanTests(unittest.TestCase):

    def test_balanced_or_empty(self):
        for n in (0, 7, 105):
            self.assertFalse(plan.choose([[n] * 32 for _ in range(4)]))
        for counts in ([], [[], []], [[2], [1, 0]], [[-1], [2]]):
            with self.assertRaises(ValueError):
                plan.choose(counts)

    def test_threshold_and_limit(self):
        counts = [[51, 53], [49, 47]]
        self.assertFalse(plan.choose(counts))
        counts = [[95, 5], [1, 1], [49, 4], [6, 5]]
        self.assertEqual(len(plan.choose(counts, limit=1)), 1)
        self.assertFalse(plan.choose(counts, limit=0))

    def test_round_trip_and_peer_order(self):
        rng = random.Random(2640)
        for peers in (2, 4, 8):
            layouts = []
            for _ in range(96):
                width = rng.choice([8, 16, 32])
                counts = [[rng.randrange(10000) for _ in range(width)] for _ in range(peers)]
                moves = plan.choose(counts)
                self.assertEqual(moves, plan.choose(counts))
                self.assertLessEqual(len(moves), 4)
                identities = [(a, i) for a, i, _, _ in moves] + [(b, j) for _, _, b, j in moves]
                self.assertEqual(len(set(identities)), len(identities))
                mapped = plan.remap(counts, moves)
                self.assertEqual(plan.remap(mapped, moves), counts)
                self.assertLessEqual(max(map(sum, mapped)), max(map(sum, counts)))
                self.assertLessEqual(sum(sum(r)**2 for r in mapped), sum(sum(r)**2 for r in counts))
                layouts.append(moves)
            jobs = [plan.itinerary(layouts, r, peers) for r in range(peers)]
            for a in range(peers):
                for b in range(peers):
                    for (layer, i), (other, j) in zip(jobs[a][b], jobs[b][a], strict=True):
                        self.assertEqual(layer, other)
                        self.assertTrue((a, i, b, j) in layouts[layer] or (b, j, a, i) in layouts[layer])
