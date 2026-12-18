import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_delta_order(self):
        import torch
        dy = torch.randn(7, 128, dtype=torch.bfloat16)
        y = torch.randn_like(dy)
        ref = (y.float() * dy.float()).sum(-1)
        tile = (y.float() * dy.float()).view(-1, 16, 8).sum(-1)
        torch.testing.assert_close(tile.sum(-1), ref, rtol=1e-5, atol=1e-5)

    def test_physical_mps_cached_per_device(self):
        from qwen_runtime import physical_mps
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        api = Mock()
        api.get_physical_num_mps.side_effect = [56, 60, 64]
        physical_mps.cache_clear()
        self.addCleanup(physical_mps.cache_clear)
        with patch.dict(sys.modules, {'mate.jit.mubin.gemm': SimpleNamespace(gemm_api=api)}):
            self.assertEqual(physical_mps(0), 56)
            self.assertEqual(physical_mps(0), 56)
            self.assertEqual(physical_mps(1), 60)
            with self.assertRaisesRegex(RuntimeError, '56 or 60'):
                physical_mps(2)
        self.assertEqual(api.get_physical_num_mps.call_count, 3)

    def test_joint_grid_uses_device_count_without_reference_replay(self):
        import qwen_joint_fa as fa
        import torch
        from contextlib import ExitStack
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock, patch

        q, k, v = (
            torch.empty(2, h, 8192, 128, device='meta', dtype=torch.bfloat16).transpose(1, 2) for h in (32, 4, 4))
        y = torch.empty(8192, 2, 32, 128, device='meta', dtype=torch.bfloat16).transpose(0, 1)
        lse = torch.empty(2, 32, 8192, device='meta')
        state = SimpleNamespace(saved_tensors=(q, k, v, y, lse, None), deterministic=False, softmax_scale=128**-.5)
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch, 'musa', Mock(), create=True))
            stack.enter_context(patch.object(fa, 'VERIFY_WARMUP', False))
            stack.enter_context(patch.object(fa, '_supported', return_value=True))
            stack.enter_context(patch.object(fa, '_reduce', MagicMock()))
            stack.enter_context(patch.object(fa, '_vpack', MagicMock()))
            finish = stack.enter_context(patch.object(fa, 'finish'))
            runtime = stack.enter_context(patch.object(fa, 'runtime_for_device'))
            for n in (56, 60):
                launch = Mock()
                runtime.return_value = (launch, 'path', Mock(return_value=0), None, n)
                fa.joint_grad(state, y, [None] * 8)
                self.assertEqual(launch.call_args.args[-1], n)
            self.assertEqual(finish.call_count, 2)
