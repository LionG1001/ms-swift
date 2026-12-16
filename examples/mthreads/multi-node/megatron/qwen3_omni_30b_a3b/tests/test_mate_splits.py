"""Exercise the row-count handoff without a cluster or a MUSA runtime."""
import sys
import torch
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_mate_splits import ExpertSplits  # noqa: E402
from qwen_permute_reuse import dispatch_with_probs  # noqa: E402


class ExpertSplitsTest(unittest.TestCase):

    def setUp(self):
        self.cache = ExpertSplits(capacity=2)
        self.device = torch.device('cpu')

    def publish(self, rows):
        host = torch.tensor(rows, dtype=torch.long)
        splits = host.int()
        self.cache.publish(host, splits)
        return splits

    def test_same_total_different_experts_reverse_backward_order(self):
        left = [0, 3] * 16
        right = [3, 0] * 16
        a = self.publish(left)
        b = self.publish(right)
        with ThreadPoolExecutor(max_workers=1) as worker:
            for rows, expected in [(right, b), (left, a)]:
                for _ in range(4):
                    self.assertIs(worker.submit(self.cache.get, rows, self.device).result(), expected)
        self.assertEqual(self.cache.counts, {'published': 2, 'hit': 8})

    def test_eviction_empty_experts_and_misses(self):
        a = [0] * 32
        b = [262144] + [0] * 31
        first = self.publish(a)
        self.publish(b)
        current = self.publish(a)
        self.publish([1] * 32)
        self.assertIs(self.cache.get(a, self.device), current)
        self.assertIsNot(first, current)
        restored = self.cache.get(b, self.device)
        self.assertEqual(restored.dtype, torch.int32)
        self.assertEqual(restored.tolist(), b)
        self.assertEqual(self.cache.counts['miss'], 1)
        self.assertEqual(self.cache.counts['evictions'], 1)
        with self.assertRaises(ValueError):
            ExpertSplits(capacity=0)

    def test_device_isolation_and_stream_lifetime(self):
        rows = [2] * 32
        cpu = self.publish(rows)
        target = Mock(type='musa')
        splits = Mock(device=target)
        self.cache.publish(cpu.long(), splits)
        with patch('qwen_mate_splits.torch.musa', create=True) as runtime:
            self.assertIs(self.cache.get(rows, target), splits)
            splits.record_stream.assert_called_once_with(runtime.current_stream.return_value)
            runtime.current_stream.assert_called_once_with(target)
        self.assertIs(self.cache.get(rows, self.device), cpu)

    def test_publish_after_copy_completes(self):
        mask = torch.eye(32, dtype=torch.bool)
        host = torch.zeros(32, dtype=torch.long)
        ready = Mock()
        ready.synchronize.side_effect = lambda: host.fill_(1)
        splits = torch.ones(32, dtype=torch.int32)
        dispatcher = SimpleNamespace(_qwen_local_packet=(mask, host, ready), _qwen_local_splits=splits)
        hidden = torch.randn(32, 4)
        probs = torch.eye(32)
        permute = Mock(return_value=(hidden, probs, None, None, None))
        out, rows, weights = dispatch_with_probs(dispatcher, hidden, probs, permute, False, self.cache)
        ready.synchronize.assert_called_once()
        self.assertIs(out, hidden)
        self.assertIs(weights, probs)
        self.assertIs(rows, host)
        self.assertIsNone(dispatcher._qwen_local_packet)
        self.assertIsNone(dispatcher._qwen_local_splits)
        self.assertIs(self.cache.get([1] * 32, self.device), splits)


if __name__ == '__main__':
    unittest.main()
