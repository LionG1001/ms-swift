import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace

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
