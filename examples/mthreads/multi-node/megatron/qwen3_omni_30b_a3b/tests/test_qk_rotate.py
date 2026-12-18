"""Exercise the fused gradient and the per-attention guard on CPU."""
import os
import sys
import torch
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qwen_flat_qk import _qk_grad  # noqa: E402
from qwen_mrope import rotate_pairs  # noqa: E402
from qwen_qk_rotate import _angles, _fused_norm, install_rotary  # noqa: E402


class QKRotateTest(unittest.TestCase):

    def setUp(self):
        cfg = SimpleNamespace(
            apply_rope_fusion=False,
            multi_latent_attention=False,
            rotary_interleaved=False,
            attention_scaling=1.,
            no_rope_freq=None)
        self.layer = SimpleNamespace(config=cfg, training=True, layer_number=1)
        self.freq = torch.empty((8192, 2, 1, 128), device='meta')

    def test_eligibility(self):
        freq = self.freq
        self.assertIs(_angles(self.layer, (None, None, None, None, freq), {}), freq)
        for x in [None, (freq, freq.clone()), freq[:128], freq.clone().requires_grad_(True)]:
            self.assertIsNone(_angles(self.layer, (), dict(rotary_pos_emb=x)))
        for key in ('packed_seq_params', 'inference_context', 'rotary_pos_cos_sin'):
            self.assertIsNone(_angles(self.layer, (), {'rotary_pos_emb': freq, key: object()}))
        self.layer.config.no_rope_freq = [True]
        self.assertIsNone(_angles(self.layer, (), dict(rotary_pos_emb=freq)))

    def test_consumption(self):

        class Attention:

            def forward(self, rotary_pos_emb=None, mode='ok'):
                qkv = project(self, self.packed)
                if mode == 'skip':
                    return qkv
                return self._adjust_key_value_for_inference(qkv, rotary_pos_emb, mode)

            def _adjust_key_value_for_inference(self, qkv, freq, mode):
                q, k, v = qkv
                return (q.clone() if mode == 'replace' else q), k, v, (freq, freq), 'mask', None

        att = Attention()
        att.__dict__.update(vars(self.layer))
        att.q_layernorm = att.k_layernorm = SimpleNamespace(weight=None, eps=1e-6)
        att.packed = self.freq
        counts = Counter()
        options = dict(
            QWEN_MROPE_BATCH_FIRST='1', QWEN_ATTENTION_BHSD='1', QWEN_MROPE_PAIRED='1', QWEN_MROPE_PAIRED_BLOCK='2048')
        with patch.dict(os.environ, options), patch('qwen_qk_rotate.atexit.register'), patch(
                'qwen_qk_rotate.PackedRotary.apply', return_value=(self.freq, ) * 3):
            project = install_rotary(Attention, counts)
            for mode in ('skip', 'replace'):
                with self.assertRaises(RuntimeError):
                    att.forward(rotary_pos_emb=self.freq, mode=mode)
            result = att.forward(rotary_pos_emb=self.freq)
            self.assertEqual(result[3:], (None, 'mask', None))
            self.assertIsNone(project(att, self.freq))
            self.assertEqual(counts['consumed'], 1)

    @unittest.skipUnless(os.getenv('TRITON_INTERPRET') == '1', 'needs the Triton interpreter')
    def test_gradient(self):
        torch.manual_seed(7)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16)

        seq = 8
        c, s = [sample(seq, 2, 1, 128) for _ in range(2)]
        for h in (4, 32):
            rows = seq * 2 * h
            x, w, g = sample(rows, 128), sample(128), sample(2, h, seq, 128).permute(2, 0, 1, 3)
            inv = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
            ref = sample(seq, 2, 5120)
            result = ref.clone()
            a, b = [torch.empty(rows // 32, 128) for _ in range(2)]
            rot = rotate_pairs(g, c, s, 2048, backward=True)
            grid = (rows // 32, )
            _qk_grad[grid](x, w, inv, rot, ref, a, rows, 2, h, *rot.stride(), 32, enable_fp_fusion=False)
            _fused_norm[grid](
                x, w, inv, g, result, b, c, s, 2, h, *g.stride()[:3], 32, True, num_warps=4, enable_fp_fusion=False)
            self.assertTrue(torch.equal(ref.view(torch.int16), result.view(torch.int16)))
            self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
