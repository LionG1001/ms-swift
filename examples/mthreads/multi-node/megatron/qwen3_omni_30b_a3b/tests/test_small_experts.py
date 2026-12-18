"""Verify TE logical order and destination aliasing with physical BF16 row views."""
import importlib.util
import torch
import unittest
from collections import Counter
from pathlib import Path

source = Path(__file__).resolve().parents[1] / 'scripts/qwen_physical_ep.py'
spec = importlib.util.spec_from_file_location('physical', source)
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)


class SmallExpertTests(unittest.TestCase):

    def check_rows(self, sizes):
        rows = sizes + [0] * (32 - len(sizes))
        x = torch.arange(sum(rows), dtype=torch.float).to(torch.bfloat16).reshape(-1, 1)
        xs = list(x.split(rows))
        weights = list(range(32))
        output = torch.full_like(x, -1)
        expected = output.clone()
        ids = [i for i in reversed(range(32)) if 0 < rows[i] <= 256]
        for i in ids:
            expected.split(rows)[i].copy_(xs[i] + i)
        counts = Counter()
        options = dict(single_output=True, m_splits=rows, layout='TN')
        seen = []

        def grouped(a, b, out, q, dtype, **opts):
            order = ids * 2 if len(ids) == 1 else ids
            self.assertEqual(a, order)
            self.assertEqual(q, [None] * len(a))
            self.assertEqual(dtype, torch.bfloat16)
            self.assertEqual(opts, dict(single_output=False, layout='TN', m_splits=[rows[i] for i in a]))
            if len(ids) == 1:
                self.assertNotEqual(out[0].data_ptr(), out[1].data_ptr())
            for i, src, dst in zip(a, b, out):
                self.assertIs(src, xs[i])
                dst.copy_(src + i)
            seen.append(a)

        physical._restore_small(torch, grouped, weights, xs, output, rows, torch.bfloat16, options, counts)
        self.assertEqual(options, dict(single_output=True, m_splits=rows, layout='TN'))
        self.assertEqual(counts['small_calls'], int(bool(ids)))
        self.assertEqual(counts['small_experts'], len(ids))
        self.assertEqual(counts['singleton'], int(len(ids) == 1))
        self.assertEqual(len(seen), int(bool(ids)))
        self.assertTrue(torch.equal(output.view(torch.int16), expected.view(torch.int16)))

    def test_thresholds_and_empty_experts(self):
        self.check_rows([257, 1, 256, 0, 20, 0, 20, 320, 8])

    def test_singleton_uses_independent_scratch(self):
        self.check_rows([512, 0, 74, 1024])

    def test_no_small_rows(self):
        self.check_rows([257, 512, 0, 1024])
