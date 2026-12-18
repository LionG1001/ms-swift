import sys
import torch
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_frozen_vision_placeholder import wrap  # noqa: E402


class Tower(torch.nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4), requires_grad=False)

    def forward(self, x, *, grid_thw):
        return x * self.weight, [x + self.weight]


class CacheTest(unittest.TestCase):

    def test_invalidation(self):
        counts = Counter()
        model = Tower()
        owner = object()
        config = SimpleNamespace(vision_config=SimpleNamespace(in_channels=1, temporal_patch_size=1, patch_size=2))
        batch = dict(input_ids=torch.ones(1))
        embeds = torch.ones(4, requires_grad=True)

        def compute(self, x, b, visual, cfg):
            y, deep = visual(b.get('pixel_values', torch.zeros_like(x)), grid_thw=None)
            return x + y + deep[0]

        def run(b):
            out = cached(owner, embeds, b, model, config)
            self.assertTrue(torch.equal(out, compute(owner, embeds, b, model, config)))
            return out

        cached = wrap(compute, type(model), type(owner), counts)
        run(batch)
        run(batch).sum().backward()
        self.assertTrue(torch.equal(embeds.grad, torch.ones_like(embeds)))
        model.weight.add_(1)
        run(batch)
        run(dict(batch, pixel_values=torch.ones(4)))
        model.weight.requires_grad_(True)
        run(batch).sum().backward()
        self.assertIsNotNone(model.weight.grad)
        self.assertEqual(counts, dict(fills=2, hits=1, native_input=1, native_state=1))
