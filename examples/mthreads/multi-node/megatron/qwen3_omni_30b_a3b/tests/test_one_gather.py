import os
import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_one_gather import _digest  # noqa: E402


class GatherTest(unittest.TestCase):

    def test_full_buffer_and_padding(self):
        data = torch.arange(512).bfloat16()
        groups = [SimpleNamespace(buckets=[SimpleNamespace(param_data=data)])]
        initial = _digest(groups)
        self.assertEqual(initial[0][0], 1024)
        self.assertEqual(_digest(groups), initial)
        data[-1] = 0
        self.assertNotEqual(_digest(groups), initial)

    def test_install_with_synchronous_paging(self):
        import qwen_one_gather
        import qwen_optimizer_state_paging as paging

        def step():
            pass

        step._qwen_state_paging = True
        optimizer = SimpleNamespace(step=step)
        trainer = SimpleNamespace(optimizer=optimizer)
        te = SimpleNamespace(FusedAdam=Mock())
        with patch.dict(sys.modules,
                        {'transformer_engine.pytorch.optimizers': te}), patch.object(qwen_one_gather,
                                                                                     'install') as install:
            for enabled in ('0', '1'):
                with patch.dict(os.environ, QWEN_ONE_GATHER=enabled):
                    paging.install(trainer, 3)
                self.assertEqual(install.call_count, int(enabled))
            install.assert_called_once_with(optimizer, 3)
