import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_bhsd_offsets(self):
        import os
        if os.environ.get('TRITON_INTERPRET') != '1':
            self.skipTest('Triton interpreter required')
        import torch
        from unittest.mock import patch
        with patch.dict(os.environ, RANK='0'):
            from qwen_prepack import _split_qkv
            import qwen_prepack
            import atexit
            atexit.unregister(qwen_prepack.report)
        x = torch.randn(16, 1280, dtype=torch.bfloat16)
        q, k, v = (torch.empty(16, 1024,
                               dtype=x.dtype), torch.empty(16, 128,
                                                           dtype=x.dtype), torch.empty(2, 4, 8192, 128, dtype=x.dtype))
        _split_qkv[(4, )](x, q, k, v, 4, True)
        self.assertTrue(torch.equal(q, x[:, :1024]))
        self.assertTrue(torch.equal(k, x[:, 1024:1152]))
        self.assertTrue(torch.equal(v[:, :, :2].permute(2, 0, 1, 3).reshape(-1, 128), x[:, 1152:]))
