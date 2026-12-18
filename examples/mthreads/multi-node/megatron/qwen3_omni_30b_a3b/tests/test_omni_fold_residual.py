import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Contract(unittest.TestCase):

    def test_no_context(self):
        import qwen_fold_residual as fold
        self.assertIsNone(fold.current.get())
        token = fold.current.set({'used': False})
        try:
            self.assertFalse(fold.current.get()['used'])
        finally:
            fold.current.reset(token)
        self.assertIsNone(fold.current.get())
