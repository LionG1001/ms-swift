"""CPU checks for nonempty fold selection, ordering and fallback."""
import ctypes
import sys
import torch
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
with patch.dict(sys.modules, {'qwen_compact_permutation': Mock()}):
    import qwen_ep_fanout as peer


@patch.object(peer, 'VERIFY_WARMUP', True)
class NonemptyFoldTests(unittest.TestCase):

    def setUp(self):
        self.arena = a = peer.Fanout.__new__(peer.Fanout)
        a.rows = 16384
        a.rank = 0
        a.device = torch.device('cpu')
        a.lib = Mock()
        a.handle = object()
        a.order = torch.zeros(16384, dtype=torch.uint8)
        a.writer = a.last_stream = None
        a.skip_empty = True
        a.fold_checks = [0, 0]
        a.fold_calls = [0, 0]
        a.done = Mock()
        a.check_completion = Mock()
        self.stream = Mock(musa_stream=11)
        self.index = torch.full((65536, 8), -1, dtype=torch.int64)
        self.source = torch.zeros((0, 2048), dtype=torch.bfloat16)
        self.bad = None

        def write(handle, index, x, dp, packed, order, y, n, stream, *, reference):
            self.assertIs(handle, a.handle)
            self.assertEqual((index, order, n, stream),
                             (self.index.data_ptr(), a.order.data_ptr(), self.source.size(0), 11))
            ctypes.memset(y, 0, 16384 * 2048 * 2)
            if packed and dp:
                ctypes.memset(packed, 0, 65536 * 8 * 2)
            if reference and self.bad:
                # Negative zero must fail the bitwise checks.
                dest = packed if self.bad == 'packed' else y
                ctypes.c_uint16.from_address(dest).value = 0x8000
            return 0

        a.lib.fold_nonempty.side_effect = lambda *args: write(*args, reference=False)
        a.lib.fold_rows.side_effect = lambda *args: write(*args, reference=True)

    def call(self, backward=False):
        with patch.object(torch, 'musa', Mock(), create=True):
            torch.musa.current_stream.return_value = self.stream
            dp = self.source.new_empty(self.source.shape[0]) if backward else None
            return self.arena.fold(self.index, self.source, dp)

    def test_reference_epochs_and_empty_rank(self):
        for _ in range(5):
            self.call()
            _, packed = self.call(True)
            self.assertEqual(torch.count_nonzero(packed).item(), 0)
        self.assertEqual(self.arena.fold_checks, [4, 4])
        self.assertEqual(self.arena.fold_calls, [5, 5])
        self.assertEqual(self.arena.lib.fold_nonempty.call_count, 10)
        self.assertEqual(self.arena.lib.fold_rows.call_count, 8)
        self.assertEqual(self.arena.check_completion.call_count, 8)

    def test_fallback(self):
        self.arena.skip_empty = False
        self.call()
        self.arena.lib.fold_rows.assert_called_once()
        self.arena.lib.fold_nonempty.assert_not_called()
        self.assertEqual(self.arena.fold_checks, [0, 0])

    def test_mismatches(self):
        self.source = torch.ones((1, 2048), dtype=torch.bfloat16)
        self.index[0, 0] = 0
        for self.bad in ('output', 'packed'):
            with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                self.call(self.bad == 'packed')
        self.assertEqual(self.arena.fold_checks, [0, 0])

    def test_no_extra_epoch_without_verification(self):
        with patch.object(peer, 'VERIFY_WARMUP', False):
            for _ in range(4):
                self.call()
                self.call(True)
        self.assertEqual(self.arena.fold_checks, [0, 0])
        self.assertEqual(self.arena.fold_calls, [4, 4])
        self.assertEqual(self.arena.lib.fold_nonempty.call_count, 8)
        self.arena.lib.fold_rows.assert_not_called()
