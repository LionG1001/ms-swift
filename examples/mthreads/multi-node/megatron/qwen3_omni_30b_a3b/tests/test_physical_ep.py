"""Exercise the physical view hooks on CPU and check the row contract."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

source = Path(__file__).resolve().parents[1] / 'scripts/qwen_physical_ep.py'
spec = importlib.util.spec_from_file_location('qwen_physical_ep', source)
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)


class PhysicalTests(unittest.TestCase):

    def test_view_is_pinned_per_layer(self):

        class Projection:
            fp8 = False
            num_gemms = 32

            def __init__(self, shape):
                self.params = [SimpleNamespace(shape=shape, offset=i) for i in reversed(range(32))]

            def _get_weight_tensors(self):
                return self.params

        class Layer:

            def __init__(self):
                self.token_dispatcher = SimpleNamespace(_qwen_fanout=SimpleNamespace(enabled=True))
                self.config = SimpleNamespace(add_bias_linear=False)
                self.experts = SimpleNamespace(linear_fc1=Projection((1536, 2048)), linear_fc2=Projection((2048, 768)))

            def forward(self):
                return [proj._get_weight_tensors() for proj in (self.experts.linear_fc1, self.experts.linear_fc2)]

        def adjacent(values):
            return [v.offset for v in values] == list(range(32))

        modules = {
            'megatron.core.transformer.moe.moe_layer': SimpleNamespace(MoELayer=Layer),
            'transformer_engine.pytorch.module.grouped_linear': SimpleNamespace(GroupedLinear=Projection),
            'qwen_mate_wgrad': SimpleNamespace(_adjacent=adjacent),
        }
        with patch.dict(sys.modules, modules), patch.object(physical.atexit, 'register'):
            physical.install()
        layer = Layer()
        for _ in range(2):
            for values, proj in zip(layer.forward(), vars(layer.experts).values(), strict=True):
                self.assertTrue(adjacent(values))
                self.assertEqual(values, proj.params[::-1])
        for attr in ('warmup', 'shape', 'layout', 'fp8', 'bias'):
            other = Layer()
            if attr == 'warmup':
                other.token_dispatcher._qwen_fanout.enabled = False
            elif attr == 'shape':
                other.experts.linear_fc2.params[0].shape = (1024, 768)
            elif attr == 'layout':
                other.experts.linear_fc2.params[1].offset += 1
            elif attr == 'fp8':
                other.experts.linear_fc1.fp8 = True
            else:
                other.config.add_bias_linear = True
            other.forward()
            other.token_dispatcher._qwen_fanout.enabled = True
            for values, proj in zip(other.forward(), vars(other.experts).values(), strict=True):
                self.assertIs(values, proj.params)

    def test_reverse_block_offsets_keep_slot_order(self):
        # Reference contract across two tile boundaries with empty experts and empty tokens.
        tokens = [[], [0, 3, 31], [4], [3, 5], list(range(8))] * 27
        groups = [[i for i, row in enumerate(tokens) if e in row] for e in range(32)]
        packed = [(i, e) for e in reversed(range(32)) for i in groups[e]]
        slots = [[] for _ in tokens]
        offset = 0
        for rank in range(32):
            expert = 31 - rank
            for block in range(0, len(tokens), 64):
                rows = [i for i in groups[expert] if block <= i < block + 64]
                for j, i in enumerate(rows):
                    slots[i].insert(0, offset + j)
                offset += len(rows)
        self.assertEqual(sorted(x for row in slots for x in row), list(range(len(packed))))
        for i, row in enumerate(tokens):
            self.assertEqual([packed[x] for x in slots[i]], [(i, e) for e in row])
