"""Check local input lifetimes and transport selection without a MUSA device."""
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
class LocalInputTests(unittest.TestCase):

    def test_both_ep_groups_vote(self):
        peers = [(rank, None, True) for rank in range(8)]
        self.assertTrue(peer._use_local_rows(peers))
        for rank in range(8):
            votes = peers.copy()
            votes[rank] = (rank, None, False)
            self.assertFalse(peer._use_local_rows(votes))
        for votes in (peers[::-1], peers[:4], peers[:7] + peers[:1]):
            with self.assertRaises(RuntimeError):
                peer._use_local_rows(votes)

    def setUp(self):
        self.arena = peer.Fanout.__new__(peer.Fanout)
        self.arena.local_checks = [0, 0]
        self.arena.lib = Mock()
        self.arena.check_completion = Mock()
        self.source = torch.arange(8).bfloat16()
        self.arena.local_input = (self.source, self.source._version)

    def test_reject_mutation(self):
        self.source.view(-1)[1] += 1
        with self.assertRaisesRegex(RuntimeError, 'input changed'):
            self.arena._consume_local((), self.source, None)
        self.arena.lib.consume_local.assert_not_called()

    def consume(self, backward=False, bad=None, rows=1):
        y = torch.ones((rows, 8), dtype=torch.bfloat16)
        p = None if backward else torch.full((rows, ), -0., dtype=torch.bfloat16)
        self.arena.local_input = (self.source, self.source._version)
        check = rows and self.arena.local_checks[int(backward)] < 4

        def run(x, ref, ref_p):
            self.assertEqual(x, self.source.data_ptr())
            self.assertEqual(bool(ref), bool(check))
            self.assertEqual(bool(ref_p), bool(check and not backward))
            if ref:
                ctypes.memmove(ref, y.data_ptr(), y.numel() * y.element_size())
                if bad == 'output':
                    y.zero_()
            if ref_p:
                ctypes.memmove(ref_p, p.data_ptr(), p.numel() * p.element_size())
                if bad == 'weight':
                    p.zero_()
            return 0

        self.arena.lib.consume_local.side_effect = run
        self.arena._consume_local((), y, p)
        self.assertIsNone(self.arena.local_input)

    def test_independent_check_limits(self):
        self.consume(rows=0)
        self.assertEqual(self.arena.local_checks, [0, 0])
        for backward in [False, True] * 5:
            self.consume(backward)
        self.assertEqual(self.arena.local_checks, [4, 4])
        self.assertEqual(self.arena.check_completion.call_count, 8)

    def test_bitwise_output_and_signed_zero(self):
        for name in ['weight', 'output']:
            with self.assertRaisesRegex(RuntimeError, name + ' mismatch'):
                self.consume(bad=name)
            self.assertEqual(self.arena.local_checks, [0, 0])
