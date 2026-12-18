import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_device_status(self):
        from qwen_edp2 import check
        check(0)
        with self.assertRaisesRegex(RuntimeError, 'EDP2 IPC'):
            check(1)
