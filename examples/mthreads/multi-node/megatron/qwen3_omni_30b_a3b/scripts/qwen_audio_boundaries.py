"""Pack audio by utterance and reuse only the integer indices determined by its lengths."""
import atexit
import os
import torch
from collections import Counter
from functools import lru_cache, wraps
from qwen_runtime import VERIFY_WARMUP


def layout(sizes, n_window):
    """Compute host offsets. Each sample starts at a fresh chunk boundary."""
    window = 2 * n_window
    width = min(max(sizes), window)
    chunks = []
    copies = []
    src = dst = 0
    for n in sizes:
        count, tail = divmod(n, window)
        chunks.extend([window] * count)
        if tail:
            chunks.append(tail)
        copies.append((src, dst, n))
        src += n
        dst = len(chunks) * width
    return width, tuple(chunks), tuple(copies)


def pack(features, width, chunks, copies):
    result = features.new_zeros((len(chunks) * width, features.shape[0]))
    for src, dst, n in copies:
        result[dst:dst + n].copy_(features[:, src:src + n].T)
    return result.view(len(chunks), width, features.shape[0]).transpose(1, 2)


def wrap_encoder(original, ops, stats, target='musa'):

    @lru_cache(maxsize=8)
    def lookup(sizes, window, infer, device, dtype):
        width, chunks, copies = layout(sizes, window)
        # Keep the original implementation for all discrete boundary decisions.
        feature_lens = torch.tensor(sizes, device=device, dtype=dtype)
        chunk_lengths = torch.tensor(chunks, device=device, dtype=torch.long)
        valid = ops.get_valid_indices(chunk_lengths, window)
        cu = ops.get_audio_cu_seqlens(chunk_lengths, feature_lens, infer, window)
        if int(cu[-1]) != valid.numel():
            raise RuntimeError('Audio window boundaries do not span all valid frames')
        stats['builds'] += 1
        result = (chunk_lengths, valid, cu)
        return width, chunks, copies, result, tuple(t._version for t in result)

    @wraps(original)
    def forward(self, input_features=None, feature_lens=None, *args, **kwargs):
        if (input_features is None or not self.training or not torch.is_grad_enabled()
                or input_features.device.type != target or input_features.ndim != 2 or input_features.requires_grad
                or feature_lens is None or feature_lens.ndim != 1 or feature_lens.device != input_features.device
                or feature_lens.dtype not in (torch.int32, torch.int64) or self.n_window != 50
                or self.n_window_infer < 2 * self.n_window or any(
                    k in kwargs
                    for k in ('padded_feature', 'chunk_lengths', 'valid_indices', 'cu_seqlens', 'max_seqlen'))):
            stats['fallback'] += 1
            return original(self, input_features, feature_lens, *args, **kwargs)
        sizes = tuple(feature_lens.tolist())
        if not sizes or min(sizes) <= 0 or sum(sizes) != input_features.size(1):
            stats['fallback'] += 1
            return original(self, input_features, feature_lens, *args, **kwargs)
        width, chunks, copies, metadata, versions = lookup(sizes, self.n_window, self.n_window_infer,
                                                           feature_lens.device, feature_lens.dtype)
        if versions != tuple(t._version for t in metadata):
            raise RuntimeError('Audio metadata modified in place')
        lengths, valid, cu = metadata
        padded = pack(input_features, width, chunks, copies)
        if VERIFY_WARMUP and stats['checked'] < 2:
            expected, lens = ops.chunk_and_pad_features(input_features, feature_lens, self.n_window)
            indices = ops.get_valid_indices(lens, self.n_window)
            sums = ops.get_audio_cu_seqlens(lens, feature_lens, self.n_window_infer, self.n_window)
            for left, right in zip((padded, *metadata), (expected, lens, indices, sums)):
                if left.stride() != right.stride() or left.dtype != right.dtype or not torch.equal(left, right):
                    raise RuntimeError('Audio values, layout or window boundaries differ')
            stats['checked'] += 1
        stats['calls'] += 1
        return original(
            self,
            input_features,
            feature_lens,
            *args,
            padded_feature=padded,
            chunk_lengths=lengths,
            valid_indices=valid,
            cu_seqlens=cu,
            **kwargs)

    return forward


def install():
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as ops
    cls = ops.Qwen3OmniMoeAudioEncoder
    if getattr(cls.forward, '_omni_audio_boundaries', False):
        return
    stats = Counter()
    cls.forward = wrap_encoder(cls.forward, ops, stats)
    cls.forward._omni_audio_boundaries = True
    atexit.register(lambda: print(f"QWEN_AUDIO_BOUNDARIES rank={os.environ['RANK']} counts={dict(stats)}", flush=True))
