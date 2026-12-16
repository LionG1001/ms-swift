"""Check MATE dispatch and storage views without the training image."""
import os
import sys
import torch
import unittest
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
        original = Mock(return_value='TE')
        grouped = SimpleNamespace(general_grouped_gemm=original)
        self.ragged = Mock()
        stubs = {
            'mate.gemm': SimpleNamespace(ragged_k_moe_gemm_16bit=None, ragged_m_moe_gemm_16bit=self.ragged),
            'transformer_engine.pytorch.cpp_extensions':
            SimpleNamespace(gemm=SimpleNamespace(_empty_tensor=lambda: None)),
            'transformer_engine.pytorch.module': SimpleNamespace(grouped_linear=grouped),
        }
        stack.enter_context(patch.dict(sys.modules, stubs))
        stack.enter_context(patch.dict(os.environ, QWEN_MATE_FORWARD='1', QWEN_MATE_DEFER_WGRAD_ORDER='0'))
        stack.enter_context(patch.object(mate.atexit, 'register'))
        stack.enter_context(patch.object(mate, 'current_context', return_value=7))
        stack.enter_context(patch.object(mate, '_PROJECTIONS', {(3, 5): 'fc1', (5, 2): 'fc2'}))
        # Only the split upload is mocked. Run view construction with actual storage offsets.
        self.upload = Mock(return_value='splits')
        stack.enter_context(
            patch.object(mate, 'torch', SimpleNamespace(tensor=self.upload, bfloat16=torch.bfloat16,
                                                        int32=torch.int32)))
        self.counts = mate.install(dgrad=True)
        self.call = grouped.general_grouped_gemm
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
            out, aux, unused = self.call(*args, m_splits=self.rows, single_output=True, use_bias=False)
            self.assertIs(out, args[2])
            self.assertEqual(aux + unused, [None] * 64)
            x, w, s, y = self.ragged.call_args.args
            self.assertEqual(w.shape, (32, m, k))
            self.assertEqual(x.shape, (sum(self.rows), k))
            self.assertEqual(x.data_ptr(), args[1][1].data_ptr())
            self.assertEqual(w.data_ptr(), args[0][0].data_ptr())
            self.assertIs(y, out[0])
            self.assertEqual(s, 'splits')
            self.upload.assert_called_with(self.rows, dtype=torch.int32, device=device)
            self.assertEqual(self.ragged.call_args.kwargs,
                             dict(gemm_mode='per_expert', major_b_mode='K', backend='mubin'))
            self.assertEqual(self.counts['forward_' + key], 1)

    def test_fallback(self):
        args = self.fixture()

        def fallback(tensors, **opts):
            opts.setdefault('m_splits', self.rows)
            opts.setdefault('single_output', True)
            self.assertEqual(self.call(*tensors, **opts), 'TE')

        with patch.dict(os.environ, QWEN_MATE_FORWARD='0'):
            fallback(args)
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
