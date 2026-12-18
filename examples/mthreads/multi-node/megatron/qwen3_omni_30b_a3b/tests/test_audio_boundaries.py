"""Check per-utterance packing, cache keys and fallbacks on CPU."""
import sys
import torch
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_audio_boundaries import layout, pack, wrap_encoder  # noqa: E402


def reference(x, sizes, window):
    parts = []
    for sample in x.T.split(sizes.tolist()):
        parts.extend(sample.split(2 * window))
    return torch.nn.utils.rnn.pad_sequence(parts, batch_first=True).transpose(1, 2), torch.tensor(list(map(len, parts)))


class AudioBoundaryTest(unittest.TestCase):

    def setUp(self):
        self.encoder = SimpleNamespace(training=True, n_window=50, n_window_infer=800)
        ops = SimpleNamespace(
            chunk_and_pad_features=reference,
            get_valid_indices=lambda chunks, window: torch.arange(chunks.sum()),
            get_audio_cu_seqlens=lambda chunks, sizes, infer, window: sizes.cumsum(0))
        self.stats = Counter()
        self.run = wrap_encoder(lambda encoder, x, sizes, **kw: kw, ops, self.stats, 'cpu')

    def test_offsets(self):
        for sizes in [(1, ), (50, 1, 30), (99, 100, 101), (200, 200), (150, 100, 103, 599), (56009, 56009)]:
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(sum(sizes), 4, dtype=dtype).T
                width, chunks, copies = layout(sizes, 50)
                padded = pack(x, width, chunks, copies)
                expected, lengths = reference(x, torch.tensor(sizes), 50)
                self.assertTrue(torch.equal(padded, expected))
                self.assertEqual(padded.stride(), expected.stride())
                self.assertEqual(tuple(lengths.tolist()), chunks)

    @patch('qwen_audio_boundaries.VERIFY_WARMUP', True)
    def test_new_audio_with_repeated_lengths(self):
        sizes = torch.tensor([101, 99])
        first = self.run(self.encoder, torch.zeros(4, 200), sizes)
        second = self.run(self.encoder, torch.ones(4, 200), sizes)
        self.assertIs(first['valid_indices'], second['valid_indices'])
        self.assertEqual(second['padded_feature'].sum().item(), 800)
        self.assertEqual(first['padded_feature'].sum().item(), 0)
        self.run(self.encoder, torch.zeros(4, 200), sizes.flip(0))
        self.encoder.n_window_infer = 400
        self.run(self.encoder, torch.zeros(4, 200), sizes)
        self.assertEqual(self.stats, dict(calls=4, checked=2, builds=3))

    def test_modified_metadata(self):
        x, sizes = torch.ones(4, 103), torch.tensor([100, 3])
        result = self.run(self.encoder, x, sizes)
        result['valid_indices'].zero_()
        with self.assertRaisesRegex(RuntimeError, 'modified in place'):
            self.run(self.encoder, x, sizes)

    def test_preserve_caller_metadata_and_gradient_path(self):
        x, sizes = torch.ones(4, 103), torch.tensor([100, 3])
        marker = object()
        self.assertIs(self.run(self.encoder, x, sizes, padded_feature=marker)['padded_feature'], marker)
        self.assertEqual(self.run(self.encoder, x.requires_grad_(), sizes), {})
        self.assertEqual(self.run(self.encoder, x.detach(), torch.tensor([100, 4])), {})
        self.encoder.training = False
        self.assertEqual(self.run(self.encoder, x.detach(), sizes), {})
        self.assertEqual(self.stats, dict(fallback=4))
