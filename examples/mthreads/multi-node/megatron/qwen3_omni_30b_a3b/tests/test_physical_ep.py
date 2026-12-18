"""Exercise the physical view hooks on CPU and check the row contract."""
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

source = Path(__file__).resolve().parents[1] / 'scripts/qwen_physical_ep.py'
spec = importlib.util.spec_from_file_location('qwen_physical_ep', source)
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)


class PhysicalTests(unittest.TestCase):

    def test_view_is_pinned_per_layer(self):
        self.check_order('te')

    def test_mate_requires_physical_context_and_falls_back_in_logical_order(self):
        self.check_order('mate')

    def check_order(self, backend):

        bf16 = object()
        seen = []

        def gemm(weights, inputs, out, *args, **opts):
            seen.append(([w.offset for w in weights], inputs, out, opts))
            return out, None, None

        class Projection:
            fp8 = False
            num_gemms = 32

            def __init__(self, shape):
                self.params = [SimpleNamespace(shape=shape, offset=i, dtype=bf16) for i in reversed(range(32))]

            def forward(self, inputs, out, rows, **opts):
                return module.general_grouped_gemm(
                    self._get_weight_tensors(),
                    inputs, [out], [None] * 32,
                    bf16,
                    single_output=True,
                    m_splits=rows,
                    **opts)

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

        module = SimpleNamespace(GroupedLinear=Projection, general_grouped_gemm=gemm)
        dispatch = Mock(return_value=False)
        modules = {
            'transformer_engine.pytorch.cpp_extensions':
            SimpleNamespace(gemm=SimpleNamespace(_empty_tensor=lambda: None)),
            'torch': SimpleNamespace(bfloat16=bf16),
            'megatron.core.transformer.moe.moe_layer': SimpleNamespace(MoELayer=Layer),
            'transformer_engine.pytorch.module': SimpleNamespace(grouped_linear=module),
            'qwen_mate_wgrad': SimpleNamespace(_adjacent=adjacent, project_forward=dispatch),
        }
        with patch.dict(sys.modules, modules), patch.object(physical.atexit, 'register'):
            with patch.dict(os.environ, QWEN_EXPERT_FORWARD=backend):
                physical.install()
        layer = Layer()
        for _ in range(2):
            for values, proj in zip(layer.forward(), vars(layer.experts).values(), strict=True):
                self.assertTrue(adjacent(values))
                self.assertEqual(values, proj.params[::-1])
        # Include empty experts and repeated lengths, using distinct sentinels per segment.
        rows = [0, 1, 2, 9] * 8
        segments = [object() for _ in rows]
        inputs = list(range(32))
        dest = SimpleNamespace(split=lambda sizes: segments if sizes == rows else None)
        proj = layer.experts.linear_fc1
        self.assertEqual(proj.forward(inputs, dest, rows)[0], [dest])
        order, xs, ys, opts = seen.pop()
        self.assertEqual(order, inputs[::-1])
        self.assertEqual(xs, inputs[::-1])
        self.assertEqual(ys, segments[::-1])
        self.assertEqual(opts['m_splits'], rows[::-1])
        self.assertFalse(opts['single_output'])
        proj.forward(inputs, dest, rows, grad=True)
        self.assertEqual(seen.pop()[:3], (inputs, inputs, [dest]))
        with self.assertRaises(RuntimeError):
            proj.forward(inputs, dest, rows, use_bias=True)
        module.general_grouped_gemm(proj.params, inputs, [dest])
        self.assertEqual(seen.pop()[:3], (inputs[::-1], inputs, [dest]))
        if backend == 'mate':
            dispatch.assert_called_once()
            dispatch.return_value = True
            out, bias, gelu = proj.forward(inputs, dest, rows)
            self.assertEqual(out, [dest])
            self.assertEqual(bias + gelu, [None] * 64)
            self.assertEqual(dispatch.call_count, 2)
            self.assertFalse(seen)
        else:
            dispatch.assert_not_called()
        for attr in ('warmup', 'shape', 'layout', 'fp8', 'bias', 'dtype'):
            other = Layer()
            if attr == 'warmup':
                other.token_dispatcher._qwen_fanout.enabled = False
            elif attr == 'shape':
                other.experts.linear_fc2.params[0].shape = (1024, 768)
            elif attr == 'layout':
                other.experts.linear_fc2.params[1].offset += 1
            elif attr == 'dtype':
                other.experts.linear_fc1.params[0].dtype = object()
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
