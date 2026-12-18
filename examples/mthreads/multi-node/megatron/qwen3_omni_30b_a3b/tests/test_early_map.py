import os
import sys
import torch
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
with patch.dict(sys.modules, {
        'transformer_engine_torch': ModuleType('tex'),
        'transformer_engine.pytorch.constants': MagicMock()
}):
    import qwen_compact_permutation as compact


class MappingTest(unittest.TestCase):

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_tile_guard(self):
        for n in (1, 32, 64, 65, 139):
            mask = torch.arange(n)[:, None] % 32 <= torch.arange(32)[None, :]
            blocks = (n + 63) // 64
            storage = torch.full((blocks * 32 + 64, ), -55, dtype=torch.int32)
            out = storage[:blocks * 32].view(32, blocks)
            compact._tile_counts[(blocks, )](mask, out, n, blocks, 64, False)
            self.assertTrue(torch.all(storage[blocks * 32:] == -55))
            expected = torch.stack([t.sum(0) for t in mask.split(64)], 1)
            self.assertTrue(torch.equal(out, expected))
            with patch.dict(os.environ, QWEN_COUNTS_FIRST='1', QWEN_EARLY_MAP='1'):
                self.assertTrue(torch.equal(compact.block_counts(mask), expected))
                self.assertTrue(torch.equal(compact.block_counts(mask, True), expected.flip([0])))

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_columns_and_holes(self):
        gen = torch.Generator().manual_seed(124)
        for n in (1, 64, 133):
            scores = torch.rand(n, 32, generator=gen)
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.scatter_(1, scores.topk(8, dim=1).indices, True)
            mask[::3] = False
            mask[:, 7] = False
            counts = compact.block_counts(mask)
            self.assertTrue(torch.equal(counts.sum(1), mask.sum(0)))
            mapping, probs = compact.build_mapping(mask, scores, counts=counts)
            transposed = mask.T.long()
            offsets = (transposed.flatten().cumsum(0) - 1).view_as(transposed).T
            valid = mapping >= 0
            self.assertTrue(torch.equal(valid.sum(1), mask.sum(1)))
            self.assertTrue(torch.equal(mapping[valid], offsets[mask]))
            self.assertTrue(torch.equal(probs[valid], scores[mask]))

    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires the Triton CPU interpreter')
    def test_physical_order(self):
        scores = torch.arange(67 * 32, dtype=torch.float32).view(67, 32)
        mask = (scores.long() % 7 == 0)
        counts = compact.block_counts(mask, True)
        self.assertTrue(torch.equal(counts.sum(1).flip([0]), mask.sum(0)))
        rows, probs = compact.build_mapping(mask, scores, True, counts=counts)
        expected = (mask.flip([1]).T.flatten().long().cumsum(0) - 1).view(32, 67).T.flip([1])
        self.assertTrue(torch.equal(rows[rows >= 0], expected[mask]))
        self.assertTrue(torch.equal(probs[rows >= 0], scores[mask]))
