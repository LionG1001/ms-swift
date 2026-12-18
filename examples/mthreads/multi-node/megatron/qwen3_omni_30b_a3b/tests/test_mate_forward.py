"""Check MATE dispatch and storage views without the training image."""
import sys
import torch
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import qwen_mate_wgrad as mate  # noqa: E402


class Shard(torch.Tensor):

    @property
    def device(self):
        return device


device = SimpleNamespace(type='musa')


class ForwardTests(unittest.TestCase):

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.ragged = Mock()
        stubs = {'mate.gemm': SimpleNamespace(ragged_m_moe_gemm_16bit=self.ragged)}
        stack.enter_context(patch.dict(sys.modules, stubs))
        stack.enter_context(patch.object(mate, '_PROJECTIONS', {(3, 5): 'fc1', (5, 2): 'fc2'}))
        # Only the split upload is mocked. Run view construction with actual storage offsets.
        self.upload = Mock(return_value='splits')
        stack.enter_context(patch('qwen_forward_splits.torch', SimpleNamespace(tensor=self.upload, int32=torch.int32)))
        self.counts = Counter()
        self.rows = [0, 2, 0, 1] * 8

    def fixture(self, m=3, k=5):

        def shard(*dims):
            return torch.empty(*dims, dtype=torch.bfloat16).as_subclass(Shard)[1:]

        w = shard(33, m, k)
        x = shard(1 + sum(self.rows), k)
        return [list(w.unbind()), list(x.split(self.rows)), [shard(1 + sum(self.rows), m)], [None] * 32, torch.bfloat16]

    def test_views_and_zero_splits(self):
        for (m, k), key in mate._PROJECTIONS.items():
            args = self.fixture(m, k)
            options = dict(m_splits=self.rows, single_output=True, use_bias=False)
            self.assertTrue(mate.project_forward(*args[:3], args[3:], options, self.counts))
            x, w, s, y = self.ragged.call_args.args
            self.assertEqual(w.shape, (32, m, k))
            self.assertEqual(x.shape, (sum(self.rows), k))
            self.assertEqual(x.data_ptr(), args[1][1].data_ptr())
            self.assertEqual(w.data_ptr(), args[0][0].data_ptr())
            self.assertIs(y, args[2][0])
            self.assertEqual(s, 'splits')
            self.upload.assert_called_with(self.rows, dtype=torch.int32, device=device)
            self.assertEqual(self.ragged.call_args.kwargs,
                             dict(gemm_mode='per_expert', major_b_mode='K', backend='mubin'))
            self.assertEqual(self.counts['forward_' + key], 1)

    def test_cached_physical_order(self):
        args = self.fixture()
        cache = Mock()
        self.counts['split_check'] = 16
        options = dict(m_splits=self.rows, single_output=True, use_bias=False)
        self.assertTrue(mate.project_forward(*args[:3], args[3:], options, self.counts, split_cache=cache))
        cache.get.assert_called_once_with(self.rows, device)
        self.assertIs(self.ragged.call_args.args[2], cache.get.return_value)
        self.upload.assert_not_called()

    def test_fallback(self):
        args = self.fixture()

        def fallback(tensors, **opts):
            opts.setdefault('m_splits', self.rows)
            opts.setdefault('single_output', True)
            self.assertFalse(mate.project_forward(*tensors[:3], tensors[3:], opts, self.counts))

        fallback(args, layout='NN')
        fallback(args, single_output=False)
        fallback(args, m_splits=[0] * 32)
        fallback(args, m_splits=self.rows[::-1])
        fallback(args, use_bias=True)
        fallback(args, gelu=True)
        fallback(args, accumulate=True)
        fallback(self.fixture(7, 5))
        for i in (0, 1):
            bad = self.fixture()
            bad[i][1] = bad[i][1].clone()
            fallback(bad)
        args[0].reverse()
        fallback(args)
        self.ragged.assert_not_called()
        self.upload.assert_not_called()
