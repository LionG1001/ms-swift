import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_publish_after_ready(self):
        import torch
        from unittest.mock import Mock
        from qwen_optimizer_state_paging import OptimizerStatePager
        pager = OptimizerStatePager([])
        a = torch.tensor([1, 2], dtype=torch.int16)
        b = a.clone()
        state = {'x': a}
        event = Mock()
        event.query.return_value = True
        event.synchronize.side_effect = lambda: self.assertIs(state['x'], a)
        pager.pending = (event, [(state, 'x', a, b)])
        pager.release()
        self.assertIs(state['x'], b)
        event.synchronize.assert_called_once()
        self.assertEqual(pager.verified, 4)
